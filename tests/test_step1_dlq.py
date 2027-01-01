from pathlib import Path

from src.step1_validate_filename import quarantine_invalid_file


def test_quarantine_moves_file_and_preserves_name_collisions(tmp_path: Path) -> None:
    incoming_a = tmp_path / "incoming_a"
    incoming_b = tmp_path / "incoming_b"
    dlq_dir = tmp_path / "dlq"
    incoming_a.mkdir()
    incoming_b.mkdir()
    first_source = incoming_a / "invalid.pdf"
    second_source = incoming_b / "invalid.pdf"
    first_source.write_bytes(b"first")
    second_source.write_bytes(b"second")

    first_destination = quarantine_invalid_file(first_source, dlq_dir)
    second_destination = quarantine_invalid_file(second_source, dlq_dir)

    assert not first_source.exists()
    assert not second_source.exists()
    assert first_destination == dlq_dir / "invalid.pdf"
    assert second_destination == dlq_dir / "invalid_1.pdf"
    assert first_destination.read_bytes() == b"first"
    assert second_destination.read_bytes() == b"second"
