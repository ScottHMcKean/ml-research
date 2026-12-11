import math

import loadtest


def test_percentile_nearest_rank():
    xs = list(range(1, 101))
    assert loadtest.pct(xs, 50) == 50
    assert loadtest.pct(xs, 95) == 95
    assert loadtest.pct(xs, 100) == 100
    assert math.isnan(loadtest.pct([], 95))


def test_records_without_key_pool_are_synthetic():
    loadtest.KEY_POOL.clear()
    recs = loadtest.manifest_records(4)
    assert len(recs) == 4


def test_key_pool_supplies_known_entities(monkeypatch):
    loadtest.KEY_POOL[:] = [{"importer_id": "KNOWN", "declarant_id": "D", "hs6_code": "111111",
                             "country_of_origin": "CN", "tax_rate": 1.0, "net_mass": 2.0,
                             "item_price": 3.0}]
    try:
        recs = loadtest.manifest_records(10, unseen_frac=0.0)
        assert all(r["importer_id"] == "KNOWN" and r["item_price"] == 3.0 for r in recs)
        recs = loadtest.manifest_records(200, unseen_frac=1.0)
        assert all(r["importer_id"] != "KNOWN" for r in recs)
    finally:
        loadtest.KEY_POOL.clear()
