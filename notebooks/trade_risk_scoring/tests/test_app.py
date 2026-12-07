import pytest
from fastapi import HTTPException

import app as app_module


def test_flags_by_probability_threshold(monkeypatch):
    monkeypatch.setattr(app_module, "_score", lambda recs: [0.9, 0.49, 0.5, 0.0])
    out = app_module.create_and_score(4)
    assert out["scored"] == 4
    assert out["flagged"] == 2  # 0.9 and 0.5 at the default 0.5 threshold
    assert out["flag_threshold"] == 0.5


def test_sends_parsed_records_to_the_endpoint(monkeypatch):
    seen = {}

    def fake_score(records):
        seen["records"] = records
        return [0.0] * len(records)

    monkeypatch.setattr(app_module, "_score", fake_score)
    app_module.create_and_score(3)
    assert len(seen["records"]) == 3
    assert set(seen["records"][0]) == {"importer_id", "declarant_id", "hs6_code",
                                       "country_of_origin", "tax_rate", "net_mass", "item_price"}


def test_count_is_clamped(monkeypatch):
    monkeypatch.setattr(app_module, "_score", lambda recs: [0.0] * len(recs))
    assert app_module.create_and_score(0)["manifest_count"] == 1


def test_missing_token_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(app_module, "AZURE_TOKEN", "")
    with pytest.raises(HTTPException) as e:
        app_module._score([{"importer_id": "x"}])
    assert e.value.status_code == 500 and "AZURE_TOKEN" in e.value.detail
