# face-recognizer

Organizzatore di foto per persona, offline. Scansiona una cartella di immagini,
rileva i volti, raggruppa per identità e crea una cartella per ogni persona
riconosciuta. Genera anche un'anteprima HTML per rinominare facilmente le
cartelle `persona_XX` con i nomi veri.

Backend: [InsightFace](https://github.com/deepinsight/insightface)
(RetinaFace + ArcFace) eseguito via [ONNX Runtime](https://onnxruntime.ai/).

## Accelerazione hardware

- **macOS Apple Silicon** → CoreML (Neural Engine / GPU)
- **Linux + NVIDIA** → CUDA
- **Altrove** → CPU fallback

La selezione è automatica: viene scelto il primo provider effettivamente
disponibile sulla macchina.

## Requisiti

- Python 3.11+ (gestito automaticamente da [uv](https://docs.astral.sh/uv/))
- macOS o Linux. Su Linux+NVIDIA serve driver CUDA installato a livello OS.
- Dipendenze di sistema:
  - Nessuna su macOS
  - Su Linux: `libgl1` per OpenCV (di solito già presente)

## Installazione

Clona o scarica il progetto, poi:

```bash
./install.sh
```

Lo script verifica/installa `uv`, scarica Python 3.11 se serve, e installa
tutte le dipendenze in un virtual environment locale (`.venv/`). Niente
viene installato a livello di sistema.

## Uso

1. Metti le foto da analizzare in `Input/` (anche in sottocartelle).
   Formati supportati: JPG, JPEG, PNG, WEBP, BMP, TIFF, HEIC.

2. Lancia:
   ```bash
   uv run python main.py
   ```

3. Al primo run viene scaricato automaticamente il modello `buffalo_l` di
   InsightFace (~300 MB) in `~/.insightface/models/`. I run successivi
   partono immediati.

4. Quando lo script termina, in `Outputs/` trovi:
   - `persona_01/`, `persona_02/`, ... — una cartella per persona, ordinate
     per numero di foto
   - `non_riconosciuti/` — volti isolati o di bassa qualità
   - `_anteprima_volti/` — crop dei volti rappresentativi
   - `anteprima.html` — apri in browser per vedere chi è chi

5. Rinomina manualmente le cartelle `persona_XX/` → `Nome Cognome/`.

## Verifica accelerazione

```bash
uv run python scripts/check_gpu.py
```

Stampa quali execution provider sta effettivamente usando ONNX Runtime.

## Tuning

Tutto in `main.py`, in cima al file:

| Parametro | Default | Descrizione |
|---|---|---|
| `TOLERANCE` | `0.4` | Soglia cosine distance per il clustering. Più bassa = più rigorosa. |
| `MIN_SAMPLES` | `2` | Minimo di volti per formare un cluster. |
| `MODEL` | `"buffalo_l"` | Modello InsightFace. `buffalo_s` è più leggero/veloce. |
| `MAX_SIDE` | `2000` | Downscale del lato lungo prima del processing. |
| `DET_SIZE` | `(640, 640)` | Risoluzione del detector. |

Se la stessa persona finisce in più cluster: alza `TOLERANCE` (es. `0.45`).
Se persone diverse vengono mescolate: abbassala (es. `0.35`).

## Privacy

Dopo il download iniziale del modello, nessuna chiamata di rete:
le foto non lasciano mai la macchina.

## Note sulle licenze

Questo progetto è solo "glue code" attorno a librerie open-source.
**Prima di un uso commerciale**, verifica le licenze dei singoli componenti:

- **InsightFace**: il codice è MIT, ma i **modelli pre-addestrati** distribuiti
  dal progetto (incluso `buffalo_l`) sono rilasciati con clausole
  **non-commercial only**. Per usi commerciali serve un modello con licenza
  compatibile o un training proprio.
- **ONNX Runtime**: MIT.
- **scikit-learn, NumPy, Pillow, OpenCV**: licenze permissive (BSD/MIT/Apache).

Questo file è solo informativo, non costituisce parere legale.
