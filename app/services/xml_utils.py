from __future__ import annotations

import xml.etree.ElementTree as ET

from memu.utils.xml import escape_xml_prose, xml_fragment

_PROSE_TAGS = {"narrative_self", "description", "prose", "section", "body",
               "add", "remove", "intention", "companion_memory"}


def extract_xml_fragment(raw: str, root_tag: str) -> ET.Element:
    fragment = xml_fragment(raw, root_tag)
    return ET.fromstring(escape_xml_prose(fragment, _PROSE_TAGS))


def xml_text(element: ET.Element | None, path: str) -> str | None:
    if element is None:
        return None
    node = element.find(path)
    if node is None:
        return None
    if node.attrib or list(node):
        raise ValueError(f"Expected plain XML text for {path}")
    if node.text is None:
        return None
    text = str(node.text).strip()
    return text or None
