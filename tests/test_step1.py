from datetime import datetime
from pathlib import Path
import sys

# Ensure 'src' is found when running the file directly with `python tests/test_stap1.py`.
# When running `pytest` from the project root, this is often already handled.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.step1_validate_filename import filter_filenames, is_valid_filename

# Fixed reference time so future/past timestamps do not expire as time passes.
FIXED_NOW = datetime(2026, 12, 12, 12, 0, 0)


def test_valid_filenames() -> None:
    valid_cases = [
        "1_1_Email (intern)_20261101235900.pdf",
        "12_345_InkomendePost_20261128141900.eml",
        "10_20_Poststuk_20261128090000.MSG",
        "99_1_Werk-stroom A_20261212115959.PDF",
    ]
    for filename in valid_cases:
        ok, reason = is_valid_filename(filename, now=FIXED_NOW)
        assert ok is True, f"Expected valid for {filename!r}, got reason: {reason}"


def test_invalid_filenames_and_reasons() -> None:
    invalid_cases = [
        ("1_1_Stap2Mail_20261101235900.pdf", "does not match"),
        ("1_1_Email (intern)_20261101235900.xml", "does not match"),
        ("1_1_Email (intern)_20261301235900.pdf", "not a valid date and time"),
        ("abc_1_Email_20261101235900.pdf", "does not match"),
        ("1_1_Email_202611012359.pdf", "does not match"),
        ("1_1_Email_20301212120001.pdf", "in the future"),
        (123, "must be a string"),  # type: ignore[arg-type]
    ]
    for filename, expected_reason_part in invalid_cases:
        ok, reason = is_valid_filename(filename, now=FIXED_NOW)
        assert ok is False, f"Expected invalid for {filename!r}"
        assert expected_reason_part.lower() in reason.lower(), (
            f"Expected {expected_reason_part!r} in reason {reason!r}"
        )


def test_filter_filenames_splits_valid_and_dlq() -> None:
    input_files = [
        "12_345_InkomendePost_20261128141900.eml",
        "fout_bestand.xml",
    ]
    result = filter_filenames(input_files)

    assert len(result["valid"]) == 1
    assert result["valid"][0]["filename"] == "12_345_InkomendePost_20261128141900.eml"

    assert len(result["dlq"]) == 1
    assert result["dlq"][0]["filename"] == "fout_bestand.xml"
    assert "reason" in result["dlq"][0]


if __name__ == "__main__":
    test_valid_filenames()
    test_invalid_filenames_and_reasons()
    test_filter_filenames_splits_valid_and_dlq()
    print("All tests for step 1 passed!")