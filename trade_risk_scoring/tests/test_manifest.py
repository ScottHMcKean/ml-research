import manifest


def test_generated_manifest_parses_to_one_record_per_declaration():
    xml, decls = manifest.generate_manifest(25)
    recs = manifest.parse_manifest(xml)
    assert len(recs) == len(decls) == 25


def test_parsed_record_shape_and_types():
    xml, _ = manifest.generate_manifest(5)
    for rec in manifest.parse_manifest(xml):
        assert set(rec) == set(manifest.REQUEST_KEYS + manifest.REQUEST_INPUTS)
        for k in manifest.REQUEST_INPUTS:
            assert isinstance(rec[k], float)
        for k in manifest.REQUEST_KEYS:
            assert isinstance(rec[k], str) and rec[k]


def test_manifest_count_attribute_matches():
    import xml.etree.ElementTree as ET
    xml, _ = manifest.generate_manifest(7)
    assert ET.fromstring(xml).get("count") == "7"
