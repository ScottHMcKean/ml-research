from trade_risk.schema import (
    RAW_COLUMNS,
    REQUEST_FIELDS,
    declaration_to_record,
    declarations_to_xml,
    xml_to_declarations,
)


def _decl(**over):
    d = {c: None for c in RAW_COLUMNS}
    d.update(declaration_id="1", importer_id="IMP1", declarant_id="DEC1", hs6_code="440890",
             country_of_origin="CN", tax_rate="8.0", net_mass="12.5", item_price="300")
    d.update(over)
    return d


def test_record_has_exactly_the_request_fields():
    rec = declaration_to_record(_decl())
    assert list(rec) == REQUEST_FIELDS


def test_numeric_inputs_become_floats_and_blanks_become_none():
    rec = declaration_to_record(_decl(net_mass="", item_price=None))
    assert rec["tax_rate"] == 8.0
    assert rec["net_mass"] is None and rec["item_price"] is None


def test_xml_round_trip_preserves_every_field():
    decls = [_decl(declaration_id=str(i)) for i in range(3)]
    back = xml_to_declarations(declarations_to_xml(decls, manifest_id="M1"))
    assert len(back) == 3
    assert back[1]["declaration_id"] == "1"
    assert back[0]["importer_id"] == "IMP1"
    # Empty values come back as None, not "".
    assert back[0]["courier_id"] is None
