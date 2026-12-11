"""Optional live checks against a deployed endpoint.

Skipped unless TRADE_RISK_PROFILE or TRADE_RISK_LIVE is set:
  TRADE_RISK_PROFILE=<profile> TRADE_RISK_ENDPOINT=trade_risk_scorer_dev pytest -m live
  TRADE_RISK_LIVE=1 pytest -m live   # CI: auth from DATABRICKS_HOST/CLIENT_ID/CLIENT_SECRET
"""

import os

import httpx
import pytest

pytestmark = pytest.mark.live
PROFILE = os.environ.get("TRADE_RISK_PROFILE")
LIVE = PROFILE or os.environ.get("TRADE_RISK_LIVE")
ENDPOINT = os.environ.get("TRADE_RISK_ENDPOINT", "trade_risk_scorer")


@pytest.fixture(scope="module")
def call():
    if not LIVE:
        pytest.skip("set TRADE_RISK_PROFILE or TRADE_RISK_LIVE to run live endpoint tests")
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient(profile=PROFILE) if PROFILE else WorkspaceClient()
    from databricks.sdk.errors import NotFound, ResourceDoesNotExist

    try:
        w.serving_endpoints.get(ENDPOINT)
    except (NotFound, ResourceDoesNotExist):
        pytest.skip(f"endpoint {ENDPOINT} does not exist yet (no approved deployment)")
    url = f"{w.config.host.rstrip('/')}/serving-endpoints/{ENDPOINT}/invocations"

    def _call(records):
        r = httpx.post(url, headers={**w.config.authenticate(), "Content-Type": "application/json"},
                       json={"dataframe_records": records}, timeout=120)
        r.raise_for_status()
        return r.json()["predictions"]

    return _call


def _rec(**over):
    rec = {"importer_id": "NEWIMPORTER", "declarant_id": "NEWDECLARANT", "hs6_code": "000000",
           "country_of_origin": "ZZ", "tax_rate": 8.0, "net_mass": 10.0, "item_price": 250.0}
    rec.update(over)
    return rec


def test_unseen_entities_score_as_probabilities(call):
    preds = call([_rec(), _rec(importer_id="ANOTHER")])
    assert len(preds) == 2
    assert all(isinstance(p, float) and 0.0 <= p <= 1.0 for p in preds)


def test_missing_raw_input_still_scores(call):
    preds = call([_rec(net_mass=None)])
    assert 0.0 <= preds[0] <= 1.0
