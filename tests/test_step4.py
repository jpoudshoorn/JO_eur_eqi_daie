from datetime import date, datetime
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.step4_xml_builder as step4


# 1. METADATA & FORMATTER TESTS

def test_parse_filename_metadata_valid() -> None:
    meta = step4.parse_filename_metadata("data/masked/12_345_InkomendePost_20261128141900.pdf")
    assert meta == {
        "inhpl": 12,
        "bnnummer": 345,
        "werkstroom": "InkomendePost",
        "filename": "12_345_InkomendePost_20261128141900.pdf",
        "brondatum": "2026-11-28",
    }


def test_parse_filename_metadata_invalid() -> None:
    assert step4.parse_filename_metadata("1_1_Stap2Mail_20261101235900.pdf") is None
    assert step4.parse_filename_metadata("1_1_Email_20261301235900.pdf") is None
    assert step4.parse_filename_metadata("ongeldig.txt") is None


def test_formatters_strict() -> None:
    assert step4.format_bsnnummer_strict(123456789) == "123456789"
    assert step4.format_bsnnummer_strict("12345") == "000012345"

    assert step4.format_achternaam_strict("  Van 't Één   ") == "Van t Een"
    assert step4.format_geboortedatum_strict(date(1990, 5, 4)) == "1990-05-04"
    assert step4.format_geboortedatum_strict("04-05-1990") == "1990-05-04"
    assert step4.format_geboortedatum_strict(datetime(1990, 5, 4, 10, 30)) == "1990-05-04"


def test_formatters_raise_on_invalid_input() -> None:
    with pytest.raises(ValueError):
        step4.format_bsnnummer_strict(None)
    with pytest.raises(ValueError):
        step4.format_bsnnummer_strict("abc")
    with pytest.raises(ValueError):
        step4.format_achternaam_strict("   ")
    with pytest.raises(ValueError):
        step4.format_geboortedatum_strict("geen-datum")


# 2. PAYLOAD & XML GENERATING TESTS

def test_build_xml_payloads_matches_and_dlq() -> None:
    file_paths = [
        "12_345_InkomendePost_20261128141900.pdf",   # match
        "99_999_Onbekend_20261128141900.pdf",        # no client in dict
        "12_345_InkomendePost_20261128141900.xml",   # invalid filename
        "10_20_Poststuk_20261128090000.pdf",         # invalid birthdate in client data
    ]
    clients_by_key = {
        (12, 345): [
            {
                "bsnnummer": "111222333",
                "achternaam": "De Vries",
                "geboortedatum": "1985-03-15",
            }
        ],
        (10, 20): [
            {
                "bsnnummer": "111222333",
                "achternaam": "Jansen",
                "geboortedatum": "ongeldig",
            }
        ],
    }

    payloads, dlq_items = step4.build_xml_payloads(file_paths, clients_by_key)

    assert len(payloads) == 1
    assert payloads[0].bnnummer == 345
    assert payloads[0].werkstroom == "InkomendePost"
    assert payloads[0].brondatum == "2026-11-28"
    assert payloads[0].achternaam == "De Vries"
    assert payloads[0].geboortedatum == "1985-03-15"

    dlq_reasons = {reason for _, reason in dlq_items}
    assert "CLIENT_NOT_FOUND" in dlq_reasons
    assert "INVALID_FILENAME" in dlq_reasons
    assert any(r.startswith("INVALID_CLIENT_DATA") for r in dlq_reasons)


def test_build_xml_and_write_xml_outputs(tmp_path: Path) -> None:
    payload = step4.XmlDocumentPayload(
        inhpl=12,
        bnnummer=345,
        werkstroom="InkomendePost",
        filename="12_345_InkomendePost_20261128141900.pdf",
        brondatum="2026-11-28",
        bsnnummer="111222333",
        achternaam="De Vries",
        geboortedatum="1985-03-15",
    )

    xml_bytes = step4.build_xml(payload)
    root = ET.fromstring(xml_bytes)

    assert root.tag == "icm"
    assert root.findtext("./document/indexes/drawer") == "Uitkeringen"
    assert root.findtext("./document/indexes/docTypeName") == "InkomendePost"
    assert root.findtext("./document/custprop/Bron") == "Uflow"
    assert root.findtext("./document/custprop/Brondatum") == "2026-11-28"
    assert root.findtext("./document/custprop/BSNnr") == "111222333"
    assert root.findtext("./document/custprop/Deelnemernaam") == "De Vries"
    assert root.findtext("./document/custprop/Deelnemernr") == "345"
    assert root.findtext("./document/custprop/Geboortedatum_deelnemer") == "1985-03-15"
    assert root.findtext("./document/documentpart/HREF") == "12_345_InkomendePost_20261128141900.pdf"

    out_dir = tmp_path / "xml_out"
    written = step4.write_xml_outputs([payload], out_dir)

    assert len(written) == 1
    assert Path(written[0]).exists()
    assert Path(written[0]).suffix == ".xml"


if __name__ == "__main__":
    pytest.main([__file__])