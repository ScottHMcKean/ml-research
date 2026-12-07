"""Single source of truth for columns, the serving request shape, and XML.

Feature engineering is done the Databricks-native way: aggregated history lives
in Unity Catalog feature tables, published to a Lakebase-backed **online feature
store**. The model is logged with `fe.log_model(training_set=...)`, so the
serving endpoint joins those online features automatically — the caller sends
only entity **keys** plus the raw request **inputs**. No manual Lakebase
connection, no token.

The app still produces an XML manifest (the receiver's on-the-wire format); it
parses the XML locally and sends records to the endpoint.
"""

from __future__ import annotations

import datetime as _dt
from xml.etree import ElementTree as ET

# Raw declaration columns, snake_cased, as they appear in the public CSV.
RAW_COLUMNS = [
    "declaration_id", "date", "office_id", "process_type", "import_type",
    "import_use", "payment_type", "mode_of_transport", "declarant_id",
    "importer_id", "seller_id", "courier_id", "hs6_code",
    "country_of_departure", "country_of_origin", "tax_rate", "tax_type",
    "country_of_origin_indicator", "net_mass", "item_price",
]

LABEL = "fraud"  # binary 0/1 target the tree model predicts

# Entity keys the endpoint uses to look up online features (one per feature table).
REQUEST_KEYS = ["importer_id", "declarant_id", "hs6_code", "country_of_origin"]

# Raw per-request inputs the model (and the on-demand UDF) need. These ride on
# the request; the aggregated features are joined server-side by key.
REQUEST_INPUTS = ["tax_rate", "net_mass", "item_price"]

# The full serving record = keys + raw inputs. `price_per_kg` is computed
# server-side by the on-demand Feature Function, so it is NOT sent.
REQUEST_FIELDS = REQUEST_KEYS + REQUEST_INPUTS

_NUMERIC_INPUTS = {"tax_rate", "net_mass", "item_price"}


def declaration_to_record(d: dict) -> dict:
    """Project a full declaration down to the serving request record."""
    rec: dict = {}
    for k in REQUEST_KEYS:
        rec[k] = d.get(k)
    for k in REQUEST_INPUTS:
        v = d.get(k)
        rec[k] = float(v) if v not in (None, "") else None
    return rec


# ---------------------------------------------------------------------------
# XML manifest (de)serialization — the app's on-the-wire format.
# ---------------------------------------------------------------------------
def declarations_to_xml(declarations: list[dict], manifest_id: str | None = None) -> str:
    root = ET.Element("manifest")
    now = _dt.datetime.now(_dt.timezone.utc)
    root.set("id", manifest_id or now.strftime("MF%Y%m%d%H%M%S"))
    root.set("generated", now.isoformat())
    root.set("count", str(len(declarations)))
    for d in declarations:
        decl = ET.SubElement(root, "declaration")
        for field in RAW_COLUMNS:
            child = ET.SubElement(decl, field)
            value = d.get(field)
            child.text = "" if value is None else str(value)
    return ET.tostring(root, encoding="unicode")


def xml_to_declarations(xml_payload: str) -> list[dict]:
    root = ET.fromstring(xml_payload)
    return [
        {field: (decl.findtext(field) or None) for field in RAW_COLUMNS}
        for decl in root.findall("declaration")
    ]
