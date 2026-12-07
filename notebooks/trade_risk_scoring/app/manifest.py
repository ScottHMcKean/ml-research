"""Generate a synthetic manifest of import declarations as XML.

Values are drawn from small vocabularies seeded from the public, synthetic
Customs Import Declaration Dataset, so some entity ids / HS6 codes / countries
match the Lakebase history and exercise the model's feature lookup. The rest are
random, which exercises the "unseen entity -> neutral prior" path.

The app deploys on its own (source_code_path: ./app), so it cannot import the
notebooks' trade_risk package. This module is the app-side copy of the request
shape; the load tester imports it too. Keep it in step with trade_risk/schema.py.
"""

from __future__ import annotations

import datetime as dt
import random
import string
from xml.etree import ElementTree as ET

FIELDS = [
    "declaration_id", "date", "office_id", "process_type", "import_type",
    "import_use", "payment_type", "mode_of_transport", "declarant_id",
    "importer_id", "seller_id", "courier_id", "hs6_code", "country_of_departure",
    "country_of_origin", "tax_rate", "tax_type", "country_of_origin_indicator",
    "net_mass", "item_price",
]

# A few real values from the dataset so lookups hit; expand as needed.
KNOWN_IMPORTERS = ["QLRUBN9", "7JD1S2X", "WI9O3I5"]
KNOWN_HS6 = ["440890", "690722", "620822"]
COUNTRIES = ["BE", "CN", "DE", "US", "JP", "KR", "VN", "IN"]
MODES = ["10", "40", "50"]
TAX_TYPES = ["A", "FEU1", "FCN1"]


def _rand_id(n: int = 7) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def _declaration(seq: int) -> dict:
    net_mass = round(random.lognormvariate(3.0, 1.2), 1)
    item_price = round(net_mass * random.lognormvariate(3.0, 1.0), 2)
    # 60% of rows reuse a known entity so Lakebase lookups fire.
    importer = random.choice(KNOWN_IMPORTERS) if random.random() < 0.6 else _rand_id()
    hs6 = random.choice(KNOWN_HS6) if random.random() < 0.6 else str(random.randint(100000, 999999))
    return {
        "declaration_id": str(90_000_000 + seq),
        "date": dt.date.today().isoformat(),
        "office_id": random.choice(["20", "30", "40"]),
        "process_type": "B",
        "import_type": "11",
        "import_use": "21",
        "payment_type": "11",
        "mode_of_transport": random.choice(MODES),
        "declarant_id": _rand_id(),
        "importer_id": importer,
        "seller_id": _rand_id(),
        "courier_id": "",
        "hs6_code": hs6,
        "country_of_departure": random.choice(COUNTRIES),
        "country_of_origin": random.choice(COUNTRIES),
        "tax_rate": str(round(random.choice([0.0, 5.2, 8.0, 13.0]), 1)),
        "tax_type": random.choice(TAX_TYPES),
        "country_of_origin_indicator": random.choice(["G", "Y", "B"]),
        "net_mass": str(net_mass),
        "item_price": str(item_price),
    }


def generate_manifest(count: int) -> tuple[str, list[dict]]:
    """Return (xml_payload, declarations)."""
    declarations = [_declaration(i) for i in range(count)]
    root = ET.Element("manifest")
    now = dt.datetime.now(dt.timezone.utc)
    root.set("id", now.strftime("MF%Y%m%d%H%M%S"))
    root.set("generated", now.isoformat())
    root.set("count", str(count))
    for d in declarations:
        decl = ET.SubElement(root, "declaration")
        for field in FIELDS:
            ET.SubElement(decl, field).text = str(d.get(field, ""))
    return ET.tostring(root, encoding="unicode"), declarations


# Entity keys the endpoint joins online features on, plus the raw inputs the model
# and the price_per_kg UDF need. Everything else in a declaration stays client-side.
REQUEST_KEYS = ["importer_id", "declarant_id", "hs6_code", "country_of_origin"]
REQUEST_INPUTS = ["tax_rate", "net_mass", "item_price"]


def parse_manifest(xml_payload: str) -> list[dict]:
    """Parse a manifest (as the receiver would) into serving records."""
    root = ET.fromstring(xml_payload)
    records = []
    for decl in root.findall("declaration"):
        rec = {k: (decl.findtext(k) or None) for k in REQUEST_KEYS}
        for k in REQUEST_INPUTS:
            v = decl.findtext(k)
            rec[k] = float(v) if v not in (None, "") else None
        records.append(rec)
    return records
