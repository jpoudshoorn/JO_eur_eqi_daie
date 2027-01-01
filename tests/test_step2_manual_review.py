from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("airflow")

from dags import pipeline_dag


def test_mid_score_moves_original_to_manual_review_and_drops_masked_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage_dir = tmp_path / "stage_step2"
    masked_dir = tmp_path / "masked"
    review_dir = tmp_path / "manual_review"
    source = stage_dir / "12_345_Workflow_20261212120000.pdf"
    source.parent.mkdir()
    source.write_bytes(b"original document")
    review_dir.mkdir()
    (review_dir / source.name).write_bytes(b"existing review item")

    def fake_mask_file(file_path: Path, output_dir: Path) -> dict[str, object]:
        output_path = output_dir / file_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"temporary masked copy")
        return {
            "output_path": str(output_path),
            "score": 35,
            "scores": [35],
            "requires_manual_review": True,
        }

    monkeypatch.setattr(pipeline_dag, "MASKED_DIR", masked_dir)
    monkeypatch.setattr(pipeline_dag, "MANUAL_REVIEW_DIR", review_dir)
    monkeypatch.setattr(pipeline_dag, "mask_file", fake_mask_file)

    result = pipeline_dag._process_step2_file(source)

    review_file = review_dir / f"{source.stem}_1{source.suffix}"
    assert result is None
    assert not source.exists()
    assert review_file.read_bytes() == b"original document"
    assert (review_dir / source.name).read_bytes() == b"existing review item"
    assert not (masked_dir / source.name).exists()
