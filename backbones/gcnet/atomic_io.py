"""Atomic file writes that tolerate short Windows sharing/permission conflicts."""
import json
import os
from pathlib import Path
import sys
import time
import uuid


def replace_with_retry(source, destination, attempts=24, initial_delay=.05, maximum_delay=1.):
    source, destination = Path(source), Path(destination)
    delay = initial_delay
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            retryable = isinstance(error, PermissionError) or getattr(error, "winerror", None) in {5, 32, 33}
            if not retryable or attempt + 1 == attempts:
                raise
            if attempt == 0:
                print(f"[SAVE_RETRY] {destination}: {error}", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(maximum_delay, delay * 1.8)


def atomic_path_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # uuid4 uses OS randomness, not the Python/NumPy/Torch training RNG streams.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    writer(temporary)
    replace_with_retry(temporary, path)


def atomic_write_json(path, value):
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_path_write(path, lambda temporary: temporary.write_text(encoded, encoding="utf-8"))
