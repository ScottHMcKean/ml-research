# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27", "databricks-sdk>=0.30"]
# ///
"""Local load test: laptop -> Azure Model Serving (trade_risk_scorer).

Replaces the AWS Databricks App client. Same wire path as the app: generate a
synthetic XML manifest, parse it to records (keys + raw inputs), POST to the
endpoint, which joins online features and scores.

Open-loop load: requests fire at a fixed arrival rate (TPS) regardless of how
fast responses come back, so queueing shows up as latency, not as lower load.

Auth comes from your Databricks CLI profile (OAuth); no token is stored.

Examples:
  uv run loadtest.py --profile <profile> --catalog <catalog> --warmup 20 --steps 1,5,11,20 --duration 30
  uv run loadtest.py --profile <profile> --catalog <catalog> --steps 11 --duration 60 --batch 1
  uv run loadtest.py --profile <profile> --catalog <catalog> --steps 1 --duration 10 --batch 500   # batch-ish
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import random
import socket
import statistics
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
from databricks.sdk import WorkspaceClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from manifest import (  # noqa: E402
    FIELDS,
    REQUEST_INPUTS,
    REQUEST_KEYS,
    generate_manifest,
    parse_manifest,
)


KEY_POOL: list[dict] = []  # real declarations from UC; filled by load_key_pool()


def load_key_pool(w: WorkspaceClient, table: str, warehouse_id: str | None, n: int) -> None:
    """Pull real declarations so feature lookups hit (unseen keys break model v4)."""
    wid = warehouse_id or next(iter(w.warehouses.list())).id
    cols = REQUEST_KEYS + REQUEST_INPUTS
    # Feature tables are built from the train split, so keep only test rows whose
    # four entities all exist there (the rest are "unseen" and fail on model v4).
    schema = table.rsplit(".", 1)[0]
    fts = {"importer_id": "importer_features", "declarant_id": "declarant_features",
           "hs6_code": "hs6_features", "country_of_origin": "country_features"}
    semi = " ".join(f"LEFT SEMI JOIN {schema}.{ft} USING ({k})" for k, ft in fts.items())
    sql = (f"SELECT {', '.join(REQUEST_KEYS)}, "
           + ", ".join(f"CAST({c} AS DOUBLE) {c}" for c in REQUEST_INPUTS)
           + f" FROM {table} {semi} WHERE split = 'test' AND "
           + " AND ".join(f"{c} IS NOT NULL" for c in REQUEST_INPUTS)
           + f" LIMIT {n}")
    r = w.statement_execution.execute_statement(statement=sql, warehouse_id=wid, wait_timeout="50s")
    if r.status.state.value != "SUCCEEDED":
        raise SystemExit(f"key pool query failed: {r.status}")
    KEY_POOL.extend(dict(zip(cols, row)) for row in r.result.data_array)


def manifest_records(n: int, unseen_frac: float = 0.0) -> list[dict]:
    """Generate an XML manifest, parse it back (as the receiver would), project to records.

    With a key pool loaded, each declaration's keys + inputs come from a real row
    (lookups hit); `unseen_frac` of rows keep random keys to exercise new entities.
    """
    xml_payload, decls = generate_manifest(n)
    if KEY_POOL:
        for d in decls:
            if random.random() >= unseen_frac:
                d.update({k: str(v) for k, v in random.choice(KEY_POOL).items()})
        xml_payload = _to_xml(decls)
    return parse_manifest(xml_payload)


def _to_xml(decls: list[dict]) -> str:
    root = ET.Element("manifest", count=str(len(decls)))
    for d in decls:
        e = ET.SubElement(root, "declaration")
        for f in FIELDS:
            ET.SubElement(e, f).text = str(d.get(f, ""))
    return ET.tostring(root, encoding="unicode")


def tcp_rtt_ms(host: str, port: int = 443, tries: int = 5) -> float:
    """Median TCP connect time to the workspace: about one network round trip.

    Client-measured latency includes this, so report it with every run.
    """
    samples = []
    for _ in range(tries):
        t0 = time.perf_counter()
        with socket.create_connection((host, port), timeout=10):
            samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples)


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(p / 100 * len(xs)) - 1))
    return xs[i]


class Auth:
    """Refreshes CLI-profile auth headers every few minutes."""

    def __init__(self, profile: str):
        self.w = WorkspaceClient(profile=profile)
        self.host = self.w.config.host.rstrip("/")
        self._h: dict = {}
        self._t = 0.0

    def headers(self) -> dict:
        if time.monotonic() - self._t > 300:
            self._h = self.w.config.authenticate()
            self._t = time.monotonic()
        return {**self._h, "Content-Type": "application/json"}


UNSEEN_FRAC = 0.0


async def one(client, url, auth, batch, results, step_tps):
    recs = manifest_records(batch, UNSEEN_FRAC)
    t0 = time.perf_counter()
    try:
        r = await client.post(url, headers=auth.headers(), json={"dataframe_records": recs})
        ok = r.status_code == 200
        err = "" if ok else f"{r.status_code}:{r.text[:120]}"
    except Exception as e:  # timeouts, connection errors
        ok, err = False, type(e).__name__
    ms = (time.perf_counter() - t0) * 1000
    results.append({"step_tps": step_tps, "latency_ms": ms, "ok": ok, "records": batch, "err": err})


async def run_step(client, url, auth, tps, duration, batch, results):
    tasks, interval, start = [], 1.0 / tps, time.perf_counter()
    n = int(tps * duration)
    for i in range(n):
        target = start + i * interval
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(client, url, auth, batch, results, tps)))
    await asyncio.gather(*tasks)
    return time.perf_counter() - start


def summarize(rows, wall, tps, batch):
    lat = [r["latency_ms"] for r in rows if r["ok"]]
    errs = [r for r in rows if not r["ok"]]
    achieved = len(lat) / wall if wall else 0
    print(
        f"{tps:>7.1f} {len(rows):>6} {len(errs):>5} {achieved:>9.1f} {achieved * batch:>9.1f} "
        f"{pct(lat, 50):>8.0f} {pct(lat, 95):>8.0f} {pct(lat, 99):>8.0f} "
        f"{(max(lat) if lat else float('nan')):>8.0f}"
    )
    if errs:
        print(f"         first error: {errs[0]['err']}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="Databricks CLI profile for the Azure workspace")
    ap.add_argument("--endpoint", default="trade_risk_scorer")
    ap.add_argument("--steps", default="1,5,11", help="comma-separated target TPS levels")
    ap.add_argument("--duration", type=float, default=30, help="seconds per step")
    ap.add_argument("--batch", type=int, default=1, help="declarations per request")
    ap.add_argument("--warmup", type=int, default=10, help="sequential warmup requests (absorbs cold start)")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--slo-ms", type=float, default=2000, help="P95 target to check against")
    ap.add_argument("--out", default="loadtest_results.csv")
    ap.add_argument("--catalog", default="main", help="catalog used by the pipeline")
    ap.add_argument("--schema", default="trade_risk", help="schema used by the pipeline")
    ap.add_argument("--table", default=None,
                    help="UC table to sample real entity keys from (default <catalog>.<schema>.declarations)")
    ap.add_argument("--warehouse-id", default=None)
    ap.add_argument("--pool", type=int, default=2000, help="real rows to sample keys from")
    ap.add_argument("--unseen-frac", type=float, default=0.0,
                    help="share of declarations with brand-new entity keys")
    ap.add_argument("--synthetic-only", action="store_true", help="skip the key pool (random keys)")
    a = ap.parse_args()

    global UNSEEN_FRAC
    UNSEEN_FRAC = a.unseen_frac
    auth = Auth(a.profile)
    a.table = a.table or f"{a.catalog}.{a.schema}.declarations"
    if not a.synthetic_only:
        print(f"Sampling {a.pool} real entities from {a.table}...")
        load_key_pool(auth.w, a.table, a.warehouse_id, a.pool)
    url = f"{auth.host}/serving-endpoints/{a.endpoint}/invocations"
    host = auth.host.split("://", 1)[-1].split("/", 1)[0]
    rtt = tcp_rtt_ms(host)
    print(f"Network: TCP connect to {host} median {rtt:.0f} ms (about one round trip; "
          f"client latency includes it)")
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
    results: list[dict] = []

    async with httpx.AsyncClient(timeout=a.timeout, limits=limits, http2=False) as client:
        if a.warmup:
            print(f"Warmup: {a.warmup} requests (first one may hit a cold start)...")
            w: list[dict] = []
            for _ in range(a.warmup):
                await one(client, url, auth, a.batch, w, 0)
            first, rest = w[0]["latency_ms"], [r["latency_ms"] for r in w[1:] if r["ok"]]
            print(f"  first {first:.0f} ms, then median {statistics.median(rest) if rest else float('nan'):.0f} ms"
                  f"  ({sum(not r['ok'] for r in w)} errors)")

        print(f"\nEndpoint {a.endpoint} @ {auth.host}  batch={a.batch}  {a.duration:.0f}s/step")
        print(f"{'tgt_tps':>7} {'reqs':>6} {'errs':>5} {'req/s':>9} {'decl/s':>9} "
              f"{'p50_ms':>8} {'p95_ms':>8} {'p99_ms':>8} {'max_ms':>8}")
        p95s = {}
        for tps in [float(s) for s in a.steps.split(",")]:
            rows: list[dict] = []
            wall = await run_step(client, url, auth, tps, a.duration, a.batch, rows)
            summarize(rows, wall, tps, a.batch)
            p95s[tps] = pct([r["latency_ms"] for r in rows if r["ok"]], 95)
            results.extend(rows)

    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["step_tps", "latency_ms", "ok", "records", "err"])
        wr.writeheader()
        wr.writerows(results)
    print(f"\nRaw latencies -> {a.out}")
    for tps, p in p95s.items():
        verdict = "PASS" if p <= a.slo_ms else "MISS"
        print(f"  {tps:>5.1f} TPS: P95 {p:.0f} ms vs {a.slo_ms:.0f} ms target -> {verdict}")


if __name__ == "__main__":
    asyncio.run(main())
