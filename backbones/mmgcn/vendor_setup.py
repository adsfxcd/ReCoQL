"""Put the backbone package on sys.path; import torch first for Windows DLL loading."""
import sys
from pathlib import Path
import torch

VENDOR = Path(__file__).resolve().parent / "vendor" / "core"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
