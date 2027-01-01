import re
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

FILENAME_PATTERN = re.compile(
    r"^(?P<inhpl>\d+)_(?P<bn>\d+)_(?P<werkstroom>[A-Za-z ()-]+)_(?P<ts>\d{14})\.(?P<filetype>eml|msg|pdf)$",
    re.IGNORECASE,
)


@dataclass
class XmlDocumentPayload:
    inhpl: int
    bnnummer: int
    werkstroom: str
    filename: str
    brondatum: str
    bsnnummer: str
    achternaam: str
    geboortedatum: str


def parse_filename_metadata(file_path: str | Path) -> dict[str, Any] | None:
    """Extract metadata from the filename and validate the timestamp."""
    path = Path(file_path)
    match = FILENAME_PATTERN.fullmatch(path.name)
    if not match:
        return None

    ts = match.group("ts")
    try:
        dt = datetime.strptime(ts, "%Y%m%d%H%M%S")
    except ValueError:
        return None

    return {
        "inhpl": int(match.group("inhpl")),
        "bnnummer": int(match.group("bn")),
        "werkstroom": match.group("werkstroom").strip(),
        "filename": path.name,
        "brondatum": dt.strftime("%Y-%m-%d"),
    }


def format_bsnnummer_strict(value: int | str | None) -> str:
    if value is None:
        raise ValueError("Missing bsnnummer")
    digits_only = re.sub(r"\D", "", str(value))
    if not digits_only:
        raise ValueError(f"Invalid bsnnummer: {value!r}")
    return digits_only.zfill(9)


def format_achternaam_strict(value: str | None) -> str:
    if not value:
        raise ValueError("Missing achternaam")
    normalized = unicodedata.normalize("NFKD", str(value))
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    cleaned = without_accents.replace("'", "").replace("’", "")
    cleaned = re.sub(r"[^A-Za-z0-9 -]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError(f"Empty achternaam after cleanup: {value!r}")
    return cleaned


def format_geboortedatum_strict(value: date | datetime | str | None) -> str:
    if value is None or value == "":
        raise ValueError("Missing geboortedatum")
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")

    raw = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    raise ValueError(f"Unsupported geboortedatum format: {value!r}")


def build_xml_payloads(
    file_paths: list[str],
    clients_by_key: dict[tuple[int, int], list[dict[str, Any]]],
) -> tuple[list[XmlDocumentPayload], list[tuple[str, str]]]:
    """Build XML payloads for each found client row; returns (payloads, dlq_items)."""
    payloads: list[XmlDocumentPayload] = []
    dlq_items: list[tuple[str, str]] = []

    for file_path in file_paths:
        meta = parse_filename_metadata(file_path)
        if not meta:
            dlq_items.append((file_path, "INVALID_FILENAME"))
            continue

        key = (meta["inhpl"], meta["bnnummer"])
        rows = clients_by_key.get(key)
        if not rows:
            dlq_items.append((file_path, "CLIENT_NOT_FOUND"))
            continue

        for row in rows:
            try:
                bsn = format_bsnnummer_strict(row.get("bsnnummer"))
                achternaam = format_achternaam_strict(row.get("achternaam"))
                geboortedatum = format_geboortedatum_strict(row.get("geboortedatum"))
            except ValueError as exc:
                dlq_items.append((file_path, f"INVALID_CLIENT_DATA: {exc}"))
                continue

            payloads.append(
                XmlDocumentPayload(
                    inhpl=meta["inhpl"],
                    bnnummer=meta["bnnummer"],
                    werkstroom=meta["werkstroom"],
                    filename=meta["filename"],
                    brondatum=meta["brondatum"],
                    bsnnummer=bsn,
                    achternaam=achternaam,
                    geboortedatum=geboortedatum,
                )
            )

    return payloads, dlq_items


def build_xml(payload: XmlDocumentPayload) -> bytes:
    """Build the <icm> XML document based on an XmlDocumentPayload."""
    root = ET.Element("icm")
    document = ET.SubElement(root, "document")

    indexes = ET.SubElement(document, "indexes")
    ET.SubElement(indexes, "drawer").text = "Uitkeringen"
    ET.SubElement(indexes, "docTypeName").text = str(payload.werkstroom)

    custprop = ET.SubElement(document, "custprop")
    ET.SubElement(custprop, "Bron").text = "Uflow"
    ET.SubElement(custprop, "Brondatum").text = str(payload.brondatum)
    ET.SubElement(custprop, "BSNnr").text = str(payload.bsnnummer)
    ET.SubElement(custprop, "Deelnemernaam").text = str(payload.achternaam)
    ET.SubElement(custprop, "Deelnemernr").text = str(payload.bnnummer)
    ET.SubElement(custprop, "Geboortedatum_deelnemer").text = str(payload.geboortedatum)

    documentpart = ET.SubElement(document, "documentpart")
    ET.SubElement(documentpart, "HREF").text = payload.filename

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def write_xml_outputs(
    payloads: list[XmlDocumentPayload],
    output_dir: str | Path,
) -> list[str]:
    """Write an XML file for each payload and return the created paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[str] = []

    for idx, payload in enumerate(payloads, start=1):
        stem = Path(payload.filename).stem
        out_file = out_dir / f"{stem}_{idx}.xml"
        out_file.write_bytes(build_xml(payload))
        written_paths.append(str(out_file))

    return written_paths