"""Synthetic manifest generator — Databricks App (FastAPI), AWS workspace.

Generates a manifest of import declarations, POSTs it as XML to the scoring
endpoint on the Azure workspace, and shows the returned fraud-risk scores.

Cross-cloud auth: the app runs on AWS but the endpoint lives on Azure, so it
authenticates to Azure with AZURE_TOKEN (supplied as an app secret), not with
its own service principal.

Env (app.yaml):
  AZURE_HOST        https host of the Azure workspace
  AZURE_ENDPOINT    serving endpoint name (default: trade_risk_scorer)
  AZURE_TOKEN       bearer token for the Azure workspace (app secret)
  REQUEST_TIMEOUT_S HTTP timeout
"""

from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from manifest import generate_manifest

AZURE_HOST = os.environ["AZURE_HOST"].rstrip("/")
AZURE_ENDPOINT = os.environ.get("AZURE_ENDPOINT", "trade_risk_scorer")
AZURE_TOKEN = os.environ.get("AZURE_TOKEN", "")
TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "300"))

INVOCATIONS_URL = f"{AZURE_HOST}/serving-endpoints/{AZURE_ENDPOINT}/invocations"

# The endpoint joins online features by these keys and derives price_per_kg from
# the raw inputs, so the app sends only keys + raw inputs.
REQUEST_KEYS = ["importer_id", "declarant_id", "hs6_code", "country_of_origin"]
REQUEST_INPUTS = ["tax_rate", "net_mass", "item_price"]

app = FastAPI(title="Trade Risk — Manifest Generator")


def _to_records(declarations: list[dict]) -> list[dict]:
    """Project full declarations to serving records (keys + numeric raw inputs)."""
    records = []
    for d in declarations:
        rec = {k: d.get(k) for k in REQUEST_KEYS}
        for k in REQUEST_INPUTS:
            v = d.get(k)
            rec[k] = float(v) if v not in (None, "") else None
        records.append(rec)
    return records


def _score(records: list[dict]) -> list[dict]:
    if not AZURE_TOKEN:
        raise HTTPException(500, "AZURE_TOKEN is not set — cannot call the Azure endpoint.")
    resp = httpx.post(
        INVOCATIONS_URL,
        headers={"Authorization": f"Bearer {AZURE_TOKEN}", "Content-Type": "application/json"},
        json={"dataframe_records": records},
        timeout=TIMEOUT_S,
    )
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, f"Azure endpoint error: {resp.text[:500]}")
    return resp.json().get("predictions", [])


@app.post("/manifests")
def create_and_score(count: int = 10):
    """Generate an XML manifest of `count` declarations, parse it to records, score."""
    count = max(1, min(count, 30_000))
    xml_payload, declarations = generate_manifest(count)
    records = _to_records(declarations)
    scores = _score(records)
    flagged = sum(1 for s in scores if (s.get("flagged") or s.get("fraud") or 0))
    return {
        "manifest_count": count,
        "scored": len(scores),
        "flagged": flagged,
        "predictions": scores[:100],  # cap the response body
    }


@app.get("/manifests/sample")
def sample_xml(count: int = 2):
    """Return just the generated XML, for inspecting the payload shape."""
    xml_payload, _ = generate_manifest(max(1, min(count, 50)))
    return {"xml": xml_payload}


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <html><head><title>Trade Risk — Manifest Generator</title>
    <style>
      body {{ font-family: DM Sans, system-ui, sans-serif; margin: 2rem; max-width: 720px; }}
      button {{ padding: .5rem 1rem; font-size: 1rem; cursor: pointer; }}
      input {{ padding: .4rem; font-size: 1rem; width: 6rem; }}
      pre {{ background: #f4f4f4; padding: 1rem; overflow: auto; }}
    </style></head>
    <body>
      <h1>Trade Risk — Manifest Generator</h1>
      <p>Generates a synthetic shipment manifest and scores it on the Azure
         endpoint <code>{AZURE_ENDPOINT}</code>.</p>
      <label>Declarations: <input id="count" type="number" value="10" min="1" max="30000"></label>
      <button onclick="run()">Generate &amp; score</button>
      <pre id="out">results appear here</pre>
      <script>
        async function run() {{
          const n = document.getElementById('count').value;
          document.getElementById('out').textContent = 'scoring...';
          const r = await fetch('/manifests?count=' + n, {{method: 'POST'}});
          document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
        }}
      </script>
    </body></html>
    """
