import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("airflow")

from dags import pipeline_dag


def _configure_dlq_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    dlq_dir = tmp_path / "dlq"
    monkeypatch.setattr(pipeline_dag, "DLQ_DIR", dlq_dir)
    monkeypatch.setattr(pipeline_dag, "DLQ_LOG_PATH", tmp_path / "logs" / "dlq_log.jsonl")
    return dlq_dir


def test_batch_database_error_keeps_files_out_of_dlq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dlq_dir = _configure_dlq_paths(monkeypatch, tmp_path)
    stage_dir = tmp_path / "stage_step2"
    monkeypatch.setattr(pipeline_dag, "STAGE_2_DIR", stage_dir)
    masked_files = [
        tmp_path / "masked" / "1_2_Workflow_20261212120000.eml",
        tmp_path / "masked" / "1_2_Workflow_20261212120100.eml",
    ]
    for masked_file in masked_files:
        masked_file.parent.mkdir(parents=True, exist_ok=True)
        masked_file.write_bytes(masked_file.name.encode())
    monkeypatch.setattr(
        pipeline_dag,
        "parse_filename_metadata",
        lambda _: {"inhpl": 1, "bnnummer": 2},
    )

    def fail_lookup(_: list[str]) -> list[dict]:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(pipeline_dag, "lookup_clients_for_keys", fail_lookup)

    with pytest.raises(RuntimeError, match="database unavailable"):
        pipeline_dag._process_step3_4_batch(
            [{"output_path": str(path)} for path in masked_files]
        )

    assert all(not path.exists() for path in masked_files)
    assert all(
        (pipeline_dag.STAGE_2_DIR / path.name).exists()
        for path in masked_files
    )
    assert not dlq_dir.exists()
    assert not (tmp_path / "logs" / "dlq_log.jsonl").exists()


def test_unexpected_file_error_moves_file_to_dlq_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dlq_dir = _configure_dlq_paths(monkeypatch, tmp_path)
    masked_file = tmp_path / "masked" / "1_2_Workflow_20261212120000.eml"
    masked_file.parent.mkdir()
    masked_file.write_bytes(b"masked message")

    def fail_build_xml(_: list[str], __: dict) -> tuple[list, list]:
        raise RuntimeError("XML processing failed")

    monkeypatch.setattr(pipeline_dag, "build_xml_payloads", fail_build_xml)

    with pytest.raises(RuntimeError, match="XML processing failed"):
        pipeline_dag._process_step3_4_file(masked_file, {})

    quarantined_file = dlq_dir / masked_file.name
    assert not masked_file.exists()
    assert quarantined_file.read_bytes() == b"masked message"
    record = json.loads((tmp_path / "logs" / "dlq_log.jsonl").read_text(encoding="utf-8"))
    assert record["reason"] == "STEP_3_4_PROCESSING_ERROR"
    assert record["dlq_path"] == str(quarantined_file)


def test_batch_uses_one_lookup_and_shares_results_across_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [
        tmp_path / "masked" / "first.eml",
        tmp_path / "masked" / "second.eml",
        tmp_path / "masked" / "third.eml",
    ]
    keys_by_name = {
        "first.eml": (1, 2),
        "second.eml": (1, 2),
        "third.eml": (3, 4),
    }
    monkeypatch.setattr(
        pipeline_dag,
        "parse_filename_metadata",
        lambda path: {
            "inhpl": keys_by_name[Path(path).name][0],
            "bnnummer": keys_by_name[Path(path).name][1],
        },
    )
    lookup_calls: list[list[str]] = []
    client_rows = [
        {"inhpl": 1, "bnnummer": 2, "achternaam": "First"},
        {"inhpl": 3, "bnnummer": 4, "achternaam": "Third"},
    ]

    def lookup(keys: list[str]) -> list[dict]:
        lookup_calls.append(keys)
        return client_rows

    processed_mappings: list[dict] = []

    def process_file(file_path: Path, clients_by_key: dict) -> list[str]:
        processed_mappings.append(clients_by_key)
        return [file_path.name]

    monkeypatch.setattr(pipeline_dag, "lookup_clients_for_keys", lookup)
    monkeypatch.setattr(pipeline_dag, "_process_step3_4_file", process_file)

    xml_paths = pipeline_dag._process_step3_4_batch(
        [{"output_path": str(path)} for path in files]
    )

    assert lookup_calls == [["1_2", "3_4"]]
    assert xml_paths == [path.name for path in files]
    assert len(processed_mappings) == len(files)
    assert all(mapping is processed_mappings[0] for mapping in processed_mappings)
    assert processed_mappings[0][(1, 2)] == [client_rows[0]]
    assert processed_mappings[0][(3, 4)] == [client_rows[1]]


def test_step4_client_failure_moves_file_to_dlq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dlq_dir = _configure_dlq_paths(monkeypatch, tmp_path)
    masked_file = tmp_path / "masked" / "1_2_Workflow_20261212120000.eml"
    masked_file.parent.mkdir()
    masked_file.write_bytes(b"masked message")
    monkeypatch.setattr(
        pipeline_dag,
        "parse_filename_metadata",
        lambda _: {"inhpl": 1, "bnnummer": 2},
    )
    monkeypatch.setattr(
        pipeline_dag,
        "build_xml_payloads",
        lambda paths, _: ([], [(paths[0], "CLIENT_NOT_FOUND")]),
    )

    assert pipeline_dag._process_step3_4_file(masked_file, {}) == []

    quarantined_file = dlq_dir / masked_file.name
    assert not masked_file.exists()
    assert quarantined_file.read_bytes() == b"masked message"
    record = json.loads((tmp_path / "logs" / "dlq_log.jsonl").read_text(encoding="utf-8"))
    assert record["reason"] == "CLIENT_NOT_FOUND"
    assert record["dlq_path"] == str(quarantined_file)


def test_success_moves_masked_email_to_output_with_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_dlq_paths(monkeypatch, tmp_path)
    output_dir = tmp_path / "output"
    monkeypatch.setattr(pipeline_dag, "OUTPUT_DIR", output_dir)
    masked_file = tmp_path / "masked" / "1_2_Workflow_20261212120000.eml"
    masked_file.parent.mkdir()
    masked_file.write_bytes(b"masked message")
    clients_by_key = {
        (1, 2): [
            {
                "inhpl": 1,
                "bnnummer": 2,
                "bsnnummer": "111222333",
                "achternaam": "Example",
                "geboortedatum": "1985-03-15",
            }
        ]
    }

    xml_paths = pipeline_dag._process_step3_4_file(masked_file, clients_by_key)

    output_email = output_dir / masked_file.name
    assert not masked_file.exists()
    assert output_email.read_bytes() == b"masked message"
    assert len(xml_paths) == 1
    xml_root = ET.parse(xml_paths[0]).getroot()
    assert xml_root.findtext("./document/documentpart/HREF") == output_email.name


def test_masked_email_is_moved_before_xml_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_dlq_paths(monkeypatch, tmp_path)
    output_dir = tmp_path / "output"
    monkeypatch.setattr(pipeline_dag, "OUTPUT_DIR", output_dir)
    masked_file = tmp_path / "masked" / "1_2_Workflow_20261212120000.eml"
    masked_file.parent.mkdir()
    masked_file.write_bytes(b"masked message")

    clients_by_key = {
        (1, 2): [
            {
                "inhpl": 1,
                "bnnummer": 2,
                "bsnnummer": "111222333",
                "achternaam": "Example",
                "geboortedatum": "1985-03-15",
            }
        ]
    }

    output_email_during_xml_write = {}

    def assert_email_first(payloads, destination):
        output_email_during_xml_write["exists"] = (
            output_dir / masked_file.name
        ).is_file()
        return pipeline_dag.write_xml_outputs(payloads, destination)

    monkeypatch.setattr(pipeline_dag, "write_xml_outputs", assert_email_first)

    pipeline_dag._process_step3_4_file(masked_file, clients_by_key)

    assert output_email_during_xml_write["exists"] is True
