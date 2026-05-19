"""Sanity check: verifica che il provider GPU/accelerator sia davvero attivo.

`get_available_providers()` può elencare CUDA anche se a runtime fallisce
(es. cuDNN mancante). Questo script forza l'init di insightface e mostra
quali provider stanno effettivamente venendo usati dai modelli caricati.

Lancio: uv run python scripts/check_gpu.py
"""
import sys

import onnxruntime as ort
from insightface.app import FaceAnalysis

from face_recognizer.providers import select_providers, ctx_id_from_providers


def main() -> int:
    print("Available ORT providers:", ort.get_available_providers())

    providers = select_providers()
    print("Providers richiesti:  ", providers)

    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=ctx_id_from_providers(providers), det_size=(640, 640))

    print("\nProvider EFFETTIVAMENTE usati dai modelli:")
    print("  det:", app.det_model.session.get_providers())
    if "recognition" in app.models:
        print("  rec:", app.models["recognition"].session.get_providers())

    print("\nSu Mac: aspettati 'CoreMLExecutionProvider' in prima posizione.")
    print("Su Linux+NVIDIA: aspettati 'CUDAExecutionProvider'.")
    print("Se vedi solo 'CPUExecutionProvider', il fallback è scattato.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
