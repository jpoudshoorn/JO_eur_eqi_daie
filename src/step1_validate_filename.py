from datetime import datetime
from pathlib import Path
import re


FILENAME_PATTERN = re.compile(
    r"^(?P<inhpl>\d+)_(?P<bn>\d+)_(?P<werkstroom>[A-Za-z ()-]+)_(?P<ts>\d{14})\.(?P<filetype>eml|msg|pdf)$",
    re.IGNORECASE,
)


def is_valid_filename(filename: str, now: datetime | None = None) -> tuple[bool, str]:
    """Validate the filename and return (is_valid, reason)."""
    if not isinstance(filename, str):
        return False, "Filename must be a string"

    match = FILENAME_PATTERN.fullmatch(filename)
    if not match:
        return False, "Filename does not match the required format or file type"

    ts = match.group("ts")
    reference_now = now or datetime.now()
    try:
        parsed_ts = datetime.strptime(ts, "%Y%m%d%H%M%S")
        if parsed_ts > reference_now:
            return False, "Timestamp is in the future"
    except ValueError:
        return False, "Timestamp is not a valid date and time"

    return True, "Valid filename"


def filter_filenames(filenames: list[str]) -> dict[str, list[dict[str, str]]]:
    """Separate valid files from DLQ items without direct side effects."""
    valid_files: list[dict[str, str]] = []
    dlq_items: list[dict[str, str]] = []

    for name in filenames:
        ok, reason = is_valid_filename(name)
        if ok:
            valid_files.append({"filename": name})
        else:
            dlq_items.append({"filename": name, "reason": reason})

    return {"valid": valid_files, "dlq": dlq_items}


def quarantine_invalid_file(source_path: str | Path, dlq_dir: str | Path) -> Path:
    source = Path(source_path)
    destination_dir = Path(dlq_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    destination = destination_dir / source.name
    suffix = 1
    while destination.exists():
        destination = destination_dir / f"{source.stem}_{suffix}{source.suffix}"
        suffix += 1

    return source.replace(destination)