from io import BytesIO
from email.message import EmailMessage
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.step2_passport_masker as stap2 


def make_test_image_bytes(width: int = 300, height: int = 200, fmt: str = "PNG") -> bytes:
    """Create a simple test image in memory without external test files."""
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# 1. BSN / DOCUMENTNUMMER / KEYWORDS TESTS

def test_validate_elfproef_valid_and_invalid() -> None:
    # 111222333: (1*9 + 1*8 + 1*7 + 2*6 + 2*5 + 2*4 + 3*3 + 3*2) - 3*1
    # = (9 + 8 + 7 + 12 + 10 + 8 + 9 + 6) - 3 = 69 - 3 = 66 -> 66 % 11 == 0
    assert stap2.validate_elfproef("111222333") is True
    assert stap2.validate_elfproef("111222334") is False
    assert stap2.validate_elfproef("12345678") is False
    assert stap2.validate_elfproef("1234567890") is False


def test_find_document_number_and_keywords() -> None:
    assert stap2.find_document_number("Document nr: NX1234567") is True
    assert stap2.find_document_number("Geen geldig nummer hier") is False

    assert stap2.find_keywords("Koninkrijk der Nederlanden - Passport") is True
    assert stap2.find_keywords("Gewone factuur voor kantoorartikelen") is False


# 2. QUICK TESTS WITH MOCKS (NO HEAVY OCR)

def test_mask_image_bytes_skips_when_no_polygons(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = make_test_image_bytes()
    monkeypatch.setattr(stap2, "mask_all_passports_in_array", lambda img: (img, 0, 0))

    out_bytes, assessment = stap2.mask_image_bytes(raw)
    assert assessment.redacted is False
    assert out_bytes == raw


def test_mask_image_bytes_redacts_when_polygons_found(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = make_test_image_bytes()

    def fake_mask(img):
        # Simulate that 1 passport was found and masked
        return img, 1, stap2.SCORE_MRZ_FOUND

    monkeypatch.setattr(stap2, "mask_all_passports_in_array", fake_mask)

    out_bytes, assessment = stap2.mask_image_bytes(raw)
    assert assessment.redacted is True
    assert isinstance(out_bytes, bytes)
    assert len(out_bytes) > 0


@pytest.mark.parametrize(
    ("score", "requires_manual_review"),
    [(24, False), (25, True), (49, True), (50, False)],
)
def test_score_band_requires_manual_review(
    score: int, requires_manual_review: bool
) -> None:
    assessment = stap2.MaskingResult(redacted=False, scores=(score,))

    assert assessment.requires_manual_review is requires_manual_review


def test_fallback_identification_score_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stap2,
        "get_ocr_engine",
        lambda: lambda *_args, **_kwargs: (None, None),
    )
    monkeypatch.setattr(stap2, "find_valid_bsn", lambda _: True)
    monkeypatch.setattr(stap2, "find_document_number", lambda _: True)
    monkeypatch.setattr(stap2, "find_keywords", lambda _: True)
    monkeypatch.setattr(stap2, "detect_face", lambda _: False)

    polygons, score = stap2.find_passport_polygons(
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100), dtype=np.uint8),
    )

    assert polygons == []
    assert score == 45


def test_image_masker_propagates_midrange_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stap2,
        "preprocess_for_ocr",
        lambda _: (np.zeros((100, 100), dtype=np.uint8), 1.0),
    )
    monkeypatch.setattr(stap2, "find_passport_polygons", lambda *_: ([], 35))
    raw = make_test_image_bytes()

    output, assessment = stap2.mask_image_bytes(raw)

    assert output == raw
    assert assessment.score == 35
    assert assessment.requires_manual_review is True


def test_mask_file_writes_output_and_returns_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # If you add the `mask_file` helper from the previous review to step 2:
    if not hasattr(stap2, "mask_file"):
        pytest.skip("mask_file nog niet toegevoegd aan stap 2")

    input_dir = tmp_path / "incoming"
    output_dir = tmp_path / "masked"
    input_dir.mkdir()

    src_file = input_dir / "12_345_InkomendePost_20261128141900.png"
    src_file.write_bytes(make_test_image_bytes())

    monkeypatch.setattr(
        stap2,
        "mask_image_bytes",
        lambda b: (b, stap2.MaskingResult(redacted=True, scores=(50,))),
    )

    result = stap2.mask_file(src_file, output_dir)
    expected_out = output_dir / src_file.name

    assert expected_out.exists()
    assert result["redacted"] is True
    assert result["score"] == 50
    assert result["scores"] == [50]
    assert result["requires_manual_review"] is False
    assert result["output_path"] == str(expected_out)


def test_mask_msg_file_converts_to_eml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "incoming"
    output_dir = tmp_path / "masked"
    input_dir.mkdir()
    src_file = input_dir / "12_345_InkomendePost_20261212120000.msg"
    src_file.write_bytes(b"fake msg")

    email_message = EmailMessage()
    email_message["Subject"] = "Outlook message"
    email_message.set_content("Message body")
    email_message.add_attachment(
        b"x" * 11000,
        maintype="image",
        subtype="png",
        filename="passport.png",
    )
    parsed_msg = MagicMock()
    parsed_msg.asEmailMessage.return_value = email_message
    monkeypatch.setattr(stap2.extract_msg, "openMsg", lambda _: parsed_msg)
    monkeypatch.setattr(
        stap2,
        "mask_image_bytes",
        lambda _: (b"masked image", stap2.MaskingResult(redacted=True, scores=(50,))),
    )

    result = stap2.mask_file(src_file, output_dir)
    expected_out = output_dir / "12_345_InkomendePost_20261212120000.eml"

    assert expected_out.exists()
    assert b"Message body" in expected_out.read_bytes()
    attachment = next(
        part for part in email_message.walk() if part.get_filename() == "passport.png"
    )
    assert attachment.get_payload(decode=True) == b"masked image"
    assert result["output_path"] == str(expected_out)
    assert result["redacted"] is True
    parsed_msg.close.assert_called_once()


def test_small_email_image_with_mid_score_is_flagged_for_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = EmailMessage()
    message.set_content("Test message")
    message.add_attachment(
        b"small image",
        maintype="image",
        subtype="png",
        filename="scan.png",
    )
    monkeypatch.setattr(
        stap2,
        "mask_image_bytes",
        lambda _: (b"small image", stap2.MaskingResult(redacted=False, scores=(35,))),
    )

    assessment = stap2.mask_email_attachments(message, "test.eml")

    assert assessment.score == 35
    assert assessment.requires_manual_review is True


# 3. OPTIONAL REAL OCR SMOKE TEST

@pytest.mark.slow
def test_real_ocr_pipeline_runs_without_crashing() -> None:
    """Verify that RapidOCR + OpenCV runs on a blank test image without errors."""
    raw = make_test_image_bytes(width=400, height=250)
    out_bytes, assessment = stap2.mask_image_bytes(raw)
    assert assessment.redacted is False
    assert out_bytes == raw