import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Any

from airflow.decorators import dag, task
from airflow.exceptions import AirflowSkipException

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.step1_validate_filename import filter_filenames, quarantine_invalid_file
from src.step2_passport_masker import mask_file
from src.step3_query_personinfo import lookup_clients_for_keys
from src.step4_xml_builder import build_xml_payloads, parse_filename_metadata, write_xml_outputs

DATA_DIR = PROJECT_ROOT / "data"
INCOMING_DIR = DATA_DIR / "incoming"
STAGE_2_DIR = DATA_DIR / "stage_step2"
MASKED_DIR = DATA_DIR / "masked"
MANUAL_REVIEW_DIR = DATA_DIR / "manual_review"
OUTPUT_DIR = DATA_DIR / "output"
DLQ_DIR = DATA_DIR / "dlq"
DLQ_LOG_PATH = DATA_DIR / "logs" / "dlq_log.jsonl"

BATCH_SIZE_THRESHOLD = 25
MAX_WAIT_MINUTES = 15


def _append_dlq(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    DLQ_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DLQ_LOG_PATH.open("a", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _quarantine_step3_4_file(
    file_path: Path,
    stage: str,
    reasons: list[str],
) -> None:
    dlq_path = quarantine_invalid_file(file_path, DLQ_DIR)
    _append_dlq(
        [
            {
                "stage": stage,
                "path": str(file_path),
                "reason": reason,
                "dlq_path": str(dlq_path),
            }
            for reason in reasons
        ]
    )


def _process_step3_4_file(
    file_path: Path,
    clients_by_key: dict[tuple[int, int], list[dict[str, Any]]],
) -> list[str]:
    handled = False
    try:
        payloads, dlq_items = build_xml_payloads([str(file_path)], clients_by_key)
        if dlq_items:
            handled = True
            _quarantine_step3_4_file(
                file_path,
                "step_4_xml",
                [reason for _, reason in dlq_items],
            )
            return []

        if not payloads:
            handled = True
            _quarantine_step3_4_file(file_path, "step_4_xml", ["NO_XML_PAYLOADS"])
            return []

        output_file_path = OUTPUT_DIR / file_path.name
        if output_file_path.exists():
            raise FileExistsError(f"Output file already exists: {output_file_path}")

        file_path.replace(output_file_path)

        xml_paths = write_xml_outputs(payloads, OUTPUT_DIR)
        if not xml_paths:
            handled = True
            _quarantine_step3_4_file(output_file_path, "step_4_xml", ["XML_OUTPUT_NOT_CREATED"])
            return []

        handled = True
        return xml_paths
    finally:
        output_file_path = OUTPUT_DIR / file_path.name
        final_file_path = file_path if file_path.is_file() else output_file_path
        if not handled and final_file_path.is_file():
            _quarantine_step3_4_file(
                final_file_path,
                "step_3_4",
                ["STEP_3_4_PROCESSING_ERROR"],
            )


def _process_step3_4_batch(masked_items: list[dict[str, Any]]) -> list[str]:
    parsed_items: list[Path] = []
    raw_keys: list[str] = []
    seen_keys: set[tuple[int, int]] = set()

    for item in masked_items:
        file_path = Path(item["output_path"])
        parsed = parse_filename_metadata(file_path)
        if not parsed:
            _quarantine_step3_4_file(file_path, "step_3_4", ["INVALID_FILENAME"])
            continue

        parsed_items.append(file_path)
        key = (parsed["inhpl"], parsed["bnnummer"])
        if key not in seen_keys:
            seen_keys.add(key)
            raw_keys.append(f"{key[0]}_{key[1]}")

    if not parsed_items:
        return []

    log.info(
        "Haal cliëntgegevens op voor %d bestanden met %d unieke sleutels.",
        len(parsed_items),
        len(raw_keys),
    )
    try:
        client_rows = lookup_clients_for_keys(raw_keys)
    except Exception:
        STAGE_2_DIR.mkdir(parents=True, exist_ok=True)
        restored_count = 0
        restore_errors: list[str] = []

        for file_path in parsed_items:
            if not file_path.is_file():
                continue

            destination = STAGE_2_DIR / file_path.name
            try:
                file_path.replace(destination)
                restored_count += 1
            except Exception as exc:
                restore_errors.append(f"{file_path.name}: {exc}")
                log.exception("Failed to restore %s to %s", file_path, STAGE_2_DIR)

        if restore_errors:
            log.error(
                "Database lookup failed and %d of %d files could not be restored: %s",
                len(restore_errors),
                len(parsed_items),
                "; ".join(restore_errors),
            )
        else:
            log.warning(
                "Database lookup failed; restored %d files to %s",
                restored_count,
                STAGE_2_DIR,
            )
        raise

    clients_by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in client_rows:
        key = (int(row["inhpl"]), int(row["bnnummer"]))
        clients_by_key.setdefault(key, []).append(row)

    all_xml_paths: list[str] = []
    for file_path in parsed_items:
        all_xml_paths.extend(_process_step3_4_file(file_path, clients_by_key))

    return all_xml_paths


def _move_to_manual_review(file_path: Path) -> Path:
    MANUAL_REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    destination = MANUAL_REVIEW_DIR / file_path.name
    suffix = 1
    while destination.exists():
        destination = MANUAL_REVIEW_DIR / f"{file_path.stem}_{suffix}{file_path.suffix}"
        suffix += 1
    return file_path.replace(destination)


def _process_step2_file(file_path: Path) -> dict[str, Any] | None:
    metadata = mask_file(file_path, MASKED_DIR)
    if metadata["requires_manual_review"]:
        output_path = Path(metadata["output_path"])
        if output_path.exists():
            output_path.unlink()
        review_path = _move_to_manual_review(file_path)
        log.warning(
            "Passport scores %s require manual review; original moved to %s",
            metadata["scores"],
            review_path,
        )
        return None

    file_path.unlink()
    return metadata


@dag(
    dag_id="step1_ingest_en_batch_gate",
    start_date=datetime.datetime(2026, 1, 1),
    schedule="* * * * *",  # Check every minute for the prototype; lightweight and fast
    catchup=False,
    max_active_runs=1,
    tags=["prototype", "ingest", "step1"],
)
def step1_ingest_en_batch_gate():
    @task
    def step_1_intake_en_validatie() -> int:
        INCOMING_DIR.mkdir(parents=True, exist_ok=True)
        STAGE_2_DIR.mkdir(parents=True, exist_ok=True)

        files = [p for p in INCOMING_DIR.iterdir() if p.is_file() and not p.name.startswith(".")]
        if not files:
            raise AirflowSkipException("No new files in data/incoming.")

        names = [p.name for p in files]
        result = filter_filenames(names)

        if result["dlq"]:
            dlq_records = []
            for item in result["dlq"]:
                source_path = INCOMING_DIR / item["filename"]
                dlq_path = quarantine_invalid_file(source_path, DLQ_DIR)
                dlq_records.append(
                    {"stage": "step_1", **item, "dlq_path": str(dlq_path)}
                )
            _append_dlq(dlq_records)

        for item in result["valid"]:
            src = INCOMING_DIR / item["filename"]
            dst = STAGE_2_DIR / item["filename"]
            src.replace(dst)

        staged_count = len([p for p in STAGE_2_DIR.iterdir() if p.is_file() and not p.name.startswith(".")])
        log.info("step 1 klaar. Totaal in stage_step2: %d", staged_count)
        return staged_count

    step_1_intake_en_validatie()


@dag(
    dag_id="step2_mask_en_direct_step3_4",
    start_date=datetime.datetime(2026, 1, 1),
    schedule="* * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["prototype", "step2", "step3", "step4"],
)
def step2_mask_en_direct_step3_4():
    @task
    def wacht_op_25_bestanden_of_15_minuten() -> list[str]:
        STAGE_2_DIR.mkdir(parents=True, exist_ok=True)
        staged_files = sorted(
            [p for p in STAGE_2_DIR.iterdir() if p.is_file() and not p.name.startswith(".")],
            key=lambda p: p.stat().st_mtime,
        )

        if not staged_files:
            raise AirflowSkipException("No files ready for step 2.")

        count = len(staged_files)
        oldest_mtime = datetime.datetime.fromtimestamp(staged_files[0].stat().st_mtime)
        waited_minutes = (datetime.datetime.now() - oldest_mtime).total_seconds() / 60.0

        threshold_met = (count >= BATCH_SIZE_THRESHOLD) or (waited_minutes >= MAX_WAIT_MINUTES)
        if not threshold_met:
            raise AirflowSkipException(
                f"Threshold not reached ({count}/{BATCH_SIZE_THRESHOLD} files, "
                f"{waited_minutes:.1f}/{MAX_WAIT_MINUTES} min)."
            )

        log.info(
            "Threshold reached (%d files, %.1f min waited) -> start step 2.",
            count,
            waited_minutes,
        )
        return [str(p) for p in staged_files]

    @task
    def step_2_maskeer_en_ruim_stage_op(staged_paths: list[str]) -> list[dict[str, Any]]:
        masked_items: list[dict[str, Any]] = []
        for path_str in staged_paths:
            src = Path(path_str)
            if not src.exists():
                continue
            metadata = _process_step2_file(src)
            if metadata is not None:
                masked_items.append(metadata)
        return masked_items

    @task
    def step_3_en_4_direct_per_bestand(masked_items: list[dict[str, Any]]) -> list[str]:
        return _process_step3_4_batch(masked_items)

    ready_files = wacht_op_25_bestanden_of_15_minuten()
    masked = step_2_maskeer_en_ruim_stage_op(ready_files)
    step_3_en_4_direct_per_bestand(masked)


step1_ingest_en_batch_gate()
step2_mask_en_direct_step3_4()