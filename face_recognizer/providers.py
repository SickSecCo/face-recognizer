"""Selezione automatica del miglior execution provider ONNX Runtime disponibile."""
from __future__ import annotations
import logging
import onnxruntime as ort

log = logging.getLogger(__name__)

# Ordine di preferenza per piattaforma. Il primo disponibile vince.
_PREFERENCE = [
    "CUDAExecutionProvider",      # Linux + NVIDIA
    "CoreMLExecutionProvider",    # macOS Apple Silicon
    "CPUExecutionProvider",       # fallback universale
]


def select_providers() -> list[str | tuple[str, dict]]:
    available = set(ort.get_available_providers())
    chosen: list[str | tuple[str, dict]] = []

    for name in _PREFERENCE:
        if name not in available:
            continue
        if name == "CUDAExecutionProvider":
            chosen.append((name, {"device_id": 0,
                                  "cudnn_conv_algo_search": "HEURISTIC"}))
        elif name == "CoreMLExecutionProvider":
            chosen.append((name, {"ModelFormat": "MLProgram",
                                  "MLComputeUnits": "ALL"}))
        else:
            chosen.append(name)

    if "CPUExecutionProvider" not in {p if isinstance(p, str) else p[0]
                                       for p in chosen}:
        chosen.append("CPUExecutionProvider")

    log.info("Execution providers selezionati: %s",
             [p if isinstance(p, str) else p[0] for p in chosen])
    return chosen


def ctx_id_from_providers(providers) -> int:
    """ctx_id=0 se c'è una GPU/accelerator, -1 per CPU only."""
    names = {p if isinstance(p, str) else p[0] for p in providers}
    return 0 if names & {"CUDAExecutionProvider",
                         "CoreMLExecutionProvider"} else -1
