"""The request shape is defined twice (notebook package and self-contained app).
These tests fail if the two copies drift apart."""

import manifest
from trade_risk import schema


def test_app_and_package_agree_on_request_shape():
    assert manifest.REQUEST_KEYS == schema.REQUEST_KEYS
    assert manifest.REQUEST_INPUTS == schema.REQUEST_INPUTS


def test_app_and_package_agree_on_xml_fields():
    assert manifest.FIELDS == schema.RAW_COLUMNS


def test_price_per_kg_is_not_sent():
    # It is computed server-side by the on-demand UC function.
    assert "price_per_kg" not in schema.REQUEST_FIELDS
