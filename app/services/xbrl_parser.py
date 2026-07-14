from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_serializer


XLINK_NS = "http://www.w3.org/1999/xlink"
XBRLI_NS = "http://www.xbrl.org/2003/instance"
XBRLDI_NS = "http://xbrl.org/2006/xbrldi"


class XbrlContext(BaseModel):
    context_ref: str
    entity_identifier: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    instant_date: str | None = None
    dimensions: dict[str, str] = Field(default_factory=dict)


class XbrlFact(BaseModel):
    concept_name: str
    namespace: str | None = None
    local_name: str
    raw_tag: str
    label: str | None = None
    value: str | None = None
    numeric_value: Decimal | None = None
    unit_ref: str | None = None
    decimals: str | None = None
    context_ref: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    instant_date: str | None = None
    entity_identifier: str | None = None
    dimensions: dict[str, str] = Field(default_factory=dict)
    is_numeric: bool = False
    raw_text: str | None = None

    @field_serializer("numeric_value")
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class XbrlDocument(BaseModel):
    source_path: str | None = None
    facts: list[XbrlFact] = Field(default_factory=list)
    contexts: dict[str, XbrlContext] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    namespace_prefixes: dict[str, str] = Field(default_factory=dict)


def parse_xbrl_file(path: str | Path) -> XbrlDocument:
    source_path = Path(path)
    namespace_prefixes = _namespace_prefixes_from_file(source_path)
    root = ET.parse(source_path).getroot()
    return _parse_root(root, namespace_prefixes, source_path=str(source_path))


def parse_xbrl_text(text: str, source_path: str | None = None) -> XbrlDocument:
    namespace_prefixes = _namespace_prefixes_from_text(text)
    root = ET.fromstring(text)
    return _parse_root(root, namespace_prefixes, source_path=source_path)


def parse_decimal_text(value: str | None) -> Decimal | None:
    if value is None:
        return None
    text = " ".join(str(value).strip().split())
    if not text or text in {"-", "--"}:
        return None

    text = text.replace("\u2212", "-")
    is_parenthesized_negative = bool(re.fullmatch(r"\(\s*[-+]?\s*[\d,]+(?:\.\d+)?\s*\)", text))
    if is_parenthesized_negative:
        text = text.strip()[1:-1]

    normalized = re.sub(r"\s+", "", text).replace(",", "")
    if is_parenthesized_negative and not normalized.startswith("-"):
        normalized = f"-{normalized.lstrip('+')}"
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", normalized):
        return None
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def _parse_root(
    root: ET.Element,
    namespace_prefixes: dict[str, str],
    *,
    source_path: str | None,
) -> XbrlDocument:
    contexts = _parse_contexts(root, namespace_prefixes)
    units = _parse_units(root, namespace_prefixes)
    labels = _parse_labels(root)
    facts = [
        fact
        for element in root.iter()
        if (fact := _fact_from_element(element, contexts, namespace_prefixes, labels)) is not None
    ]
    return XbrlDocument(
        source_path=source_path,
        facts=facts,
        contexts=contexts,
        units=units,
        namespace_prefixes=namespace_prefixes,
    )


def _namespace_prefixes_from_file(path: Path) -> dict[str, str]:
    prefixes: dict[str, str] = {}
    for _event, (prefix, uri) in ET.iterparse(path, events=("start-ns",)):
        prefixes.setdefault(uri, prefix or "")
    return prefixes


def _namespace_prefixes_from_text(text: str) -> dict[str, str]:
    prefixes: dict[str, str] = {}
    source = io.StringIO(text)
    for _event, (prefix, uri) in ET.iterparse(source, events=("start-ns",)):
        prefixes.setdefault(uri, prefix or "")
    return prefixes


def _parse_contexts(
    root: ET.Element,
    namespace_prefixes: dict[str, str],
) -> dict[str, XbrlContext]:
    contexts: dict[str, XbrlContext] = {}
    for element in root.iter():
        namespace, local_name = _split_tag(element.tag)
        if local_name != "context" or namespace not in {XBRLI_NS, None}:
            continue
        context_id = element.attrib.get("id")
        if not context_id:
            continue
        contexts[context_id] = XbrlContext(
            context_ref=context_id,
            entity_identifier=_entity_identifier(element),
            **_period_values(element),
            dimensions=_dimensions(element, namespace_prefixes),
        )
    return contexts


def _parse_units(
    root: ET.Element,
    namespace_prefixes: dict[str, str],
) -> dict[str, str]:
    units: dict[str, str] = {}
    for element in root.iter():
        namespace, local_name = _split_tag(element.tag)
        if local_name != "unit" or namespace not in {XBRLI_NS, None}:
            continue
        unit_id = element.attrib.get("id")
        if not unit_id:
            continue
        measures = [
            _prefixed_text(child.text, namespace_prefixes)
            for child in element.iter()
            if _split_tag(child.tag)[1] == "measure" and child.text
        ]
        units[unit_id] = " / ".join(measures) if measures else _clean_text(element.text)
    return units


def _fact_from_element(
    element: ET.Element,
    contexts: dict[str, XbrlContext],
    namespace_prefixes: dict[str, str],
    labels: dict[str, str],
) -> XbrlFact | None:
    context_ref = _attribute_value(element, "contextRef")
    inline_name = _attribute_value(element, "name")
    if context_ref is None:
        return None

    namespace, local_name = _split_tag(element.tag)
    if inline_name:
        raw_tag = inline_name
        concept_namespace, concept_local = _split_prefixed_name(inline_name, namespace_prefixes)
        namespace = concept_namespace or namespace
        local_name = concept_local
    else:
        raw_tag = _raw_tag(element.tag, namespace_prefixes)

    raw_text = _element_text(element)
    value = _clean_text(raw_text)
    unit_ref = _attribute_value(element, "unitRef")
    decimals = _attribute_value(element, "decimals")
    numeric_value = parse_decimal_text(value)
    is_numeric = numeric_value is not None or unit_ref is not None or decimals is not None
    context = contexts.get(context_ref)

    return XbrlFact(
        concept_name=raw_tag,
        namespace=namespace,
        local_name=local_name,
        raw_tag=raw_tag,
        label=labels.get(raw_tag) or labels.get(local_name),
        value=value,
        numeric_value=numeric_value,
        unit_ref=unit_ref,
        decimals=decimals,
        context_ref=context_ref,
        period_start=context.period_start if context else None,
        period_end=context.period_end if context else None,
        instant_date=context.instant_date if context else None,
        entity_identifier=context.entity_identifier if context else None,
        dimensions=context.dimensions if context else {},
        is_numeric=is_numeric,
        raw_text=raw_text,
    )


def _parse_labels(root: ET.Element) -> dict[str, str]:
    loc_to_concept: dict[str, str] = {}
    label_resources: dict[str, str] = {}
    arcs: list[tuple[str, str]] = []

    for element in root.iter():
        _namespace, local_name = _split_tag(element.tag)
        xlink_label = _attribute_value(element, "label", namespace=XLINK_NS)
        if local_name == "loc" and xlink_label:
            href = _attribute_value(element, "href", namespace=XLINK_NS)
            concept = _concept_from_href(href)
            if concept:
                loc_to_concept[xlink_label] = concept
        elif local_name == "label" and xlink_label:
            text = _clean_text(_element_text(element))
            if text:
                label_resources[xlink_label] = text
        elif local_name == "labelArc":
            arc_from = _attribute_value(element, "from", namespace=XLINK_NS)
            arc_to = _attribute_value(element, "to", namespace=XLINK_NS)
            if arc_from and arc_to:
                arcs.append((arc_from, arc_to))

    labels: dict[str, str] = {}
    for arc_from, arc_to in arcs:
        concept = loc_to_concept.get(arc_from)
        label = label_resources.get(arc_to)
        if concept and label:
            labels[concept] = label
            labels[_local_from_concept_reference(concept)] = label
    return labels


def _entity_identifier(context: ET.Element) -> str | None:
    for element in context.iter():
        if _split_tag(element.tag)[1] == "identifier":
            return _clean_text(element.text)
    return None


def _period_values(context: ET.Element) -> dict[str, str | None]:
    values = {"period_start": None, "period_end": None, "instant_date": None}
    for period in context.iter():
        if _split_tag(period.tag)[1] != "period":
            continue
        for child in period:
            local_name = _split_tag(child.tag)[1]
            if local_name == "startDate":
                values["period_start"] = _clean_text(child.text)
            elif local_name == "endDate":
                values["period_end"] = _clean_text(child.text)
            elif local_name == "instant":
                values["instant_date"] = _clean_text(child.text)
        break
    return values


def _dimensions(
    context: ET.Element,
    namespace_prefixes: dict[str, str],
) -> dict[str, str]:
    dimensions: dict[str, str] = {}
    for element in context.iter():
        namespace, local_name = _split_tag(element.tag)
        if namespace != XBRLDI_NS or local_name not in {"explicitMember", "typedMember"}:
            continue
        dimension = _attribute_value(element, "dimension")
        if not dimension:
            continue
        dimension_name = _prefixed_text(dimension, namespace_prefixes)
        if local_name == "explicitMember":
            dimensions[dimension_name] = _prefixed_text(_clean_text(element.text), namespace_prefixes)
        else:
            dimensions[dimension_name] = _clean_text(_element_text(element))
    return dimensions


def _attribute_value(
    element: ET.Element,
    local_name: str,
    *,
    namespace: str | None = None,
) -> str | None:
    if namespace is not None:
        return element.attrib.get(f"{{{namespace}}}{local_name}")
    if local_name in element.attrib:
        return element.attrib[local_name]
    for key, value in element.attrib.items():
        if _split_tag(key)[1] == local_name:
            return value
    return None


def _split_tag(tag: str) -> tuple[str | None, str]:
    if tag.startswith("{"):
        namespace, local = tag[1:].split("}", 1)
        return namespace, local
    return None, tag


def _raw_tag(tag: str, namespace_prefixes: dict[str, str]) -> str:
    namespace, local_name = _split_tag(tag)
    if not namespace:
        return local_name
    prefix = namespace_prefixes.get(namespace)
    return f"{prefix}:{local_name}" if prefix else local_name


def _split_prefixed_name(
    value: str,
    namespace_prefixes: dict[str, str],
) -> tuple[str | None, str]:
    if ":" not in value:
        return None, value
    prefix, local_name = value.split(":", 1)
    namespace_by_prefix = {prefix: uri for uri, prefix in namespace_prefixes.items()}
    return namespace_by_prefix.get(prefix), local_name


def _prefixed_text(value: str | None, namespace_prefixes: dict[str, str]) -> str:
    cleaned = _clean_text(value)
    if not cleaned:
        return ""
    namespace, local_name = _split_prefixed_name(cleaned, namespace_prefixes)
    if namespace is None:
        return cleaned
    prefix = namespace_prefixes.get(namespace)
    return f"{prefix}:{local_name}" if prefix else local_name


def _element_text(element: ET.Element) -> str:
    return "".join(element.itertext())


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _concept_from_href(href: str | None) -> str | None:
    if not href:
        return None
    fragment = href.rsplit("#", 1)[-1]
    return fragment or None


def _local_from_concept_reference(value: str) -> str:
    fragment = value.rsplit("#", 1)[-1]
    if ":" in fragment:
        return fragment.split(":", 1)[1]
    if "_" in fragment:
        return fragment.rsplit("_", 1)[1]
    return fragment
