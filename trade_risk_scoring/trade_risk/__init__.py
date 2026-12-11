"""Shared library for the trade-risk-scoring demo.

A cross-cloud reference build:

* An app on one workspace generates a synthetic **manifest** of import
  declarations as an XML payload.
* A gradient-boosted **tree model** on a second workspace scores each
  declaration. Model Serving joins **aggregated historical features** from a
  Lakebase-backed online feature store, then returns a fraud-risk probability.

The dataset is the public, synthetic *Customs Import Declaration Dataset*
(MIT license). It is anonymized and contains no real entities. Each row is one
declaration line — the same shape as a manifest line item.
"""

from trade_risk.schema import (
    RAW_COLUMNS,
    REQUEST_KEYS,
    REQUEST_INPUTS,
    REQUEST_FIELDS,
    LABEL,
    declaration_to_record,
    declarations_to_xml,
    xml_to_declarations,
)

__all__ = [
    "RAW_COLUMNS",
    "REQUEST_KEYS",
    "REQUEST_INPUTS",
    "REQUEST_FIELDS",
    "LABEL",
    "declaration_to_record",
    "declarations_to_xml",
    "xml_to_declarations",
]
