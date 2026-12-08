"""Put the backbone package on sys.path; import torch first for Windows DLL loading."""
import sys
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from models.deterministic import DeterministicAdaptiveAvgPool1d

# Same algebra as the original pooling; CUDA backward is deterministic.
torch.nn.AdaptiveAvgPool1d = DeterministicAdaptiveAvgPool1d
torch.use_deterministic_algorithms(True)

VENDOR = Path(__file__).resolve().parent / "vendor" / "core"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
