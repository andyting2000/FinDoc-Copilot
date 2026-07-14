from decimal import Decimal

from app.services.xbrl_parser import parse_decimal_text, parse_xbrl_text


SAMPLE_XBRL = """<?xml version="1.0" encoding="UTF-8"?>
<xbrli:xbrl
  xmlns:xbrli="http://www.xbrl.org/2003/instance"
  xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
  xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
  xmlns:my="http://example.com/mbrs">
  <xbrli:context id="D2024">
    <xbrli:entity>
      <xbrli:identifier scheme="urn:test">ENTITY-1</xbrli:identifier>
      <xbrli:segment>
        <xbrldi:explicitMember dimension="my:BusinessSegmentAxis">my:MalaysiaMember</xbrldi:explicitMember>
      </xbrli:segment>
    </xbrli:entity>
    <xbrli:period>
      <xbrli:startDate>2024-01-01</xbrli:startDate>
      <xbrli:endDate>2024-12-31</xbrli:endDate>
    </xbrli:period>
  </xbrli:context>
  <xbrli:context id="I2024">
    <xbrli:entity>
      <xbrli:identifier scheme="urn:test">ENTITY-1</xbrli:identifier>
    </xbrli:entity>
    <xbrli:period>
      <xbrli:instant>2024-12-31</xbrli:instant>
    </xbrli:period>
  </xbrli:context>
  <xbrli:unit id="MYR">
    <xbrli:measure>iso4217:MYR</xbrli:measure>
  </xbrli:unit>
  <my:Revenue contextRef="D2024" unitRef="MYR" decimals="0">1,234</my:Revenue>
  <my:TotalAssets contextRef="I2024" unitRef="MYR" decimals="-3">(5,678)</my:TotalAssets>
  <my:UnknownDisclosure contextRef="D2024">not numeric</my:UnknownDisclosure>
</xbrli:xbrl>
"""


def test_xbrl_parser_extracts_numeric_facts_with_context_unit_and_period():
    document = parse_xbrl_text(SAMPLE_XBRL, source_path="sample.xml")
    facts = {fact.local_name: fact for fact in document.facts}

    revenue = facts["Revenue"]
    assert revenue.concept_name == "my:Revenue"
    assert revenue.namespace == "http://example.com/mbrs"
    assert revenue.raw_tag == "my:Revenue"
    assert revenue.value == "1,234"
    assert revenue.numeric_value == Decimal("1234")
    assert revenue.unit_ref == "MYR"
    assert revenue.decimals == "0"
    assert revenue.context_ref == "D2024"
    assert revenue.period_start == "2024-01-01"
    assert revenue.period_end == "2024-12-31"
    assert revenue.entity_identifier == "ENTITY-1"
    assert revenue.dimensions == {"my:BusinessSegmentAxis": "my:MalaysiaMember"}
    assert revenue.is_numeric is True


def test_xbrl_parser_handles_instant_contexts_and_bracket_negatives():
    document = parse_xbrl_text(SAMPLE_XBRL)
    assets = next(fact for fact in document.facts if fact.local_name == "TotalAssets")

    assert assets.instant_date == "2024-12-31"
    assert assets.period_start is None
    assert assets.period_end is None
    assert assets.numeric_value == Decimal("-5678")
    assert assets.decimals == "-3"


def test_xbrl_parser_keeps_unknown_non_numeric_tags_without_crashing():
    document = parse_xbrl_text(SAMPLE_XBRL)
    unknown = next(fact for fact in document.facts if fact.local_name == "UnknownDisclosure")

    assert unknown.value == "not numeric"
    assert unknown.numeric_value is None
    assert unknown.is_numeric is False


def test_parse_decimal_text_rejects_ambiguous_numeric_formatting():
    assert parse_decimal_text(" 1,200 ") == Decimal("1200")
    assert parse_decimal_text("(1,200.50)") == Decimal("-1200.50")
    assert parse_decimal_text("about 1,200") is None
    assert parse_decimal_text("-") is None
