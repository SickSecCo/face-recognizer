#!/usr/bin/env python3
"""
Organizzatore foto per persona - 100% offline, zero cloud.

Cosa fa:
  1. Scansiona una cartella di foto (ricorsivo)
  2. Rileva tutti i volti e calcola embedding ArcFace 512-d (insightface)
  3. Raggruppa i volti per identità (clustering DBSCAN su cosine distance)
  4. Crea una cartella per ogni persona identificata
  5. Copia ogni foto in TUTTE le cartelle delle persone che vi compaiono
     (se in una foto ci sono Marco e Luca, la foto va in entrambe le cartelle)
  6. Genera un file HTML di anteprima con un volto per cartella,
     così puoi rinominare le cartelle "persona_01" → "Marco" facilmente.

Backend: insightface (RetinaFace + ArcFace) via ONNX Runtime.
Accelerazione: CUDA su Linux + NVIDIA, CoreML su Apple Silicon, CPU altrove.

Privacy: nessuna chiamata di rete dopo il download iniziale del modello.
"""

import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN
from insightface.app import FaceAnalysis

from face_recognizer.providers import select_providers, ctx_id_from_providers

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False


# ============================================================
#                       CONFIGURAZIONE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = str(PROJECT_ROOT / "Input")
OUTPUT_DIR = str(PROJECT_ROOT / "Outputs")

# Soglia di clustering in COSINE DISTANCE su embedding ArcFace normalizzati.
# Più bassa = più rigorosa. Range tipico per ArcFace: 0.35-0.50.
TOLERANCE = 0.4

# Quanti volti minimi per formare un "gruppo persona".
MIN_SAMPLES = 2

# "buffalo_l" = top accuratezza, ~300MB (RetinaFace + ArcFace R100)
# "buffalo_s" = leggero ~50MB, più veloce, leggermente meno preciso
MODEL = "buffalo_l"

# Downscale lato lungo prima del processing. Critico per foto da reflex (45 MP).
MAX_SIDE = 2000

# Dimensione di input del detector. Più alta = volti piccoli rilevati meglio,
# più lenta. 640 è il default insightface.
DET_SIZE = (640, 640)

GENERATE_PREVIEW = True

# ============================================================


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
if HEIC_OK:
    EXTENSIONS.add(".heic")


def collect_images(source_dir: str) -> list[Path]:
    """Trova ricorsivamente tutte le immagini nella cartella sorgente."""
    paths = []
    for p in Path(source_dir).rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            paths.append(p)
    return sorted(paths)


def load_image_bgr(path: Path, max_side: int) -> np.ndarray:
    """Carica un'immagine via PIL (così supporta HEIC) e la converte in BGR
    per insightface, ridimensionandola per non massacrare la RAM."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    return np.array(img)[:, :, ::-1]  # RGB -> BGR


def encode_faces(image_paths: list[Path], app: FaceAnalysis) -> list[dict]:
    """
    Per ogni foto rileva i volti e calcola gli embedding ArcFace 512-d.
    Restituisce una lista di dict, uno per ciascun volto trovato.
    """
    all_faces = []
    total = len(image_paths)

    for i, img_path in enumerate(image_paths, 1):
        try:
            arr = load_image_bgr(img_path, MAX_SIDE)
            faces = app.get(arr)

            for face in faces:
                all_faces.append({
                    "path": img_path,
                    "embedding": face.normed_embedding,  # 512-d, norm 1
                    "bbox": face.bbox.astype(int),       # [x1, y1, x2, y2]
                })

            print(f"  [{i}/{total}] {img_path.name}: {len(faces)} volti")
        except Exception as e:
            print(f"  ⚠️  Errore su {img_path.name}: {e}")

    return all_faces


def cluster_faces(faces: list[dict], tolerance: float, min_samples: int) -> None:
    """Aggiunge il campo 'cluster' a ogni volto, modificando la lista in-place."""
    if not faces:
        return

    embeddings = np.array([f["embedding"] for f in faces])
    clustering = DBSCAN(
        eps=tolerance,
        min_samples=min_samples,
        metric="cosine",
        n_jobs=-1,
    )
    labels = clustering.fit_predict(embeddings)

    for face, label in zip(faces, labels):
        face["cluster"] = int(label)


def organize_by_person(faces: list[dict], output_dir: str) -> dict[int, int]:
    """
    Crea le cartelle persona_XX e copia le foto.
    Se una foto contiene più persone, viene copiata in tutte le cartelle.
    Restituisce mapping {nuovo_indice: vecchio_id_cluster} per la preview.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    clusters: dict[int, set[Path]] = defaultdict(set)
    for face in faces:
        clusters[face["cluster"]].add(face["path"])

    real_clusters = sorted(
        [(cid, paths) for cid, paths in clusters.items() if cid != -1],
        key=lambda x: -len(x[1]),
    )

    index_mapping = {}
    for new_idx, (old_cid, paths) in enumerate(real_clusters, 1):
        person_dir = out / f"persona_{new_idx:02d}"
        person_dir.mkdir(exist_ok=True)
        for src in paths:
            dst = person_dir / src.name
            if dst.exists():
                dst = person_dir / f"{src.stem}_{src.parent.name}{src.suffix}"
            shutil.copy2(src, dst)
        index_mapping[new_idx] = old_cid
        print(f"  📁 persona_{new_idx:02d}: {len(paths)} foto")

    if -1 in clusters:
        noise_dir = out / "non_riconosciuti"
        noise_dir.mkdir(exist_ok=True)
        for src in clusters[-1]:
            dst = noise_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
        print(f"  ❓ non_riconosciuti: {len(clusters[-1])} foto "
              f"(volti isolati o di bassa qualità)")

    return index_mapping


def generate_preview_html(faces: list[dict], output_dir: str,
                          index_mapping: dict[int, int]) -> None:
    """Genera anteprima.html con un crop del volto rappresentativo per cluster."""
    out = Path(output_dir)
    preview_dir = out / "_anteprima_volti"
    preview_dir.mkdir(exist_ok=True)

    html_parts = [
        "<!DOCTYPE html><html lang='it'><head><meta charset='utf-8'>",
        "<title>Persone identificate</title>",
        "<style>",
        "  body{font-family:-apple-system,sans-serif;background:#111;color:#eee;"
        "padding:24px;margin:0}",
        "  h1{margin:0 0 8px}",
        "  p{color:#999;margin:0 0 24px}",
        "  .grid{display:grid;grid-template-columns:"
        "repeat(auto-fill,minmax(180px,1fr));gap:16px}",
        "  .card{background:#1e1e1e;padding:12px;border-radius:10px;"
        "text-align:center;border:1px solid #2a2a2a}",
        "  .card img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px}",
        "  .name{font-weight:600;margin-top:8px}",
        "  .count{color:#888;font-size:13px}",
        "</style></head><body>",
        f"<h1>{len(index_mapping)} persone identificate</h1>",
        "<p>Usa queste anteprime per rinominare le cartelle "
        "<code>persona_XX</code> con i nomi reali.</p>",
        "<div class='grid'>",
    ]

    for new_idx, old_cid in index_mapping.items():
        sample = next(f for f in faces if f["cluster"] == old_cid)
        try:
            # Ricarico con lo stesso downscale usato in detection,
            # così le bbox sono nelle coordinate giuste.
            img = Image.open(sample["path"]).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            arr = np.array(img)
            h, w = arr.shape[:2]
            x1, y1, x2, y2 = sample["bbox"]
            pad = max(x2 - x1, y2 - y1) // 3
            crop = arr[
                max(0, y1 - pad):min(h, y2 + pad),
                max(0, x1 - pad):min(w, x2 + pad),
            ]
            preview_path = preview_dir / f"persona_{new_idx:02d}.jpg"
            Image.fromarray(crop).save(preview_path, quality=85)

            count = sum(1 for f in faces if f["cluster"] == old_cid)
            html_parts.append(
                f"<div class='card'>"
                f"<img src='_anteprima_volti/persona_{new_idx:02d}.jpg' "
                f"alt='persona {new_idx}'>"
                f"<div class='name'>persona_{new_idx:02d}</div>"
                f"<div class='count'>{count} foto</div>"
                f"</div>"
            )
        except Exception as e:
            print(f"  ⚠️  Preview persona_{new_idx:02d} fallita: {e}")

    html_parts.append("</div></body></html>")
    (out / "anteprima.html").write_text("\n".join(html_parts), encoding="utf-8")


def main() -> int:
    print("=" * 60)
    print("  ORGANIZZATORE FOTO PER PERSONA (insightface)")
    print("=" * 60)
    if not HEIC_OK:
        print("ℹ️  pillow-heif non installato: i file .heic verranno saltati.")
    print()

    src = Path(SOURCE_DIR)
    if not src.exists():
        src.mkdir(parents=True)
        print(f"📁 Creata cartella sorgente: {SOURCE_DIR}")
        print("   Metti qui dentro le foto da analizzare e rilancia lo script.")
        return 0

    print(f"🔍 Scansione di {SOURCE_DIR}")
    images = collect_images(SOURCE_DIR)
    print(f"   {len(images)} immagini trovate\n")
    if not images:
        print("❌ Nessuna immagine trovata nella cartella sorgente.")
        return 1

    print(f"⚙️  Inizializzo modello '{MODEL}' (primo run: download ~300 MB)...")
    providers = select_providers()
    app = FaceAnalysis(name=MODEL, providers=providers)
    app.prepare(ctx_id=ctx_id_from_providers(providers), det_size=DET_SIZE)
    actual = app.det_model.session.get_providers()
    print(f"   Provider attivo: {actual[0]}\n")

    print("🧠 Rilevamento volti e calcolo embedding")
    faces = encode_faces(images, app)
    print(f"\n   Totale volti rilevati: {len(faces)}\n")
    if not faces:
        print("❌ Nessun volto rilevato.")
        return 1

    print(f"🎯 Clustering (cosine eps={TOLERANCE}, min_samples={MIN_SAMPLES})")
    cluster_faces(faces, TOLERANCE, MIN_SAMPLES)
    unique = len({f["cluster"] for f in faces if f["cluster"] != -1})
    noise = sum(1 for f in faces if f["cluster"] == -1)
    print(f"   Persone identificate: {unique}")
    print(f"   Volti non clusterizzati: {noise}\n")

    print(f"📂 Organizzazione in {OUTPUT_DIR}")
    index_mapping = organize_by_person(faces, OUTPUT_DIR)

    if GENERATE_PREVIEW and index_mapping:
        print("\n🖼️  Genero anteprima.html...")
        generate_preview_html(faces, OUTPUT_DIR, index_mapping)
        print(f"   Apri {OUTPUT_DIR}/anteprima.html nel browser")

    print("\n✅ Fatto!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
