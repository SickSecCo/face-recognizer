#!/usr/bin/env bash
# Installer one-shot per face-recognizer.
# Funziona su macOS e Linux. Idempotente: rilancialo senza paura.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==> Verifico la presenza di uv..."
if ! command -v uv >/dev/null 2>&1; then
    echo "==> uv non trovato, lo installo da astral.sh..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # Aggiungi al PATH della sessione corrente
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> uv versione: $(uv --version)"

echo "==> Sincronizzo l'ambiente virtuale (scarica Python 3.11 se serve)..."
uv sync

echo ""
echo "✅ Installazione completata."
echo ""
echo "Prossimi passi:"
echo "  1. Metti le foto da analizzare in ./Input/"
echo "  2. Lancia:  uv run python main.py"
echo "  3. (opzionale) Verifica GPU/accelerator:  uv run python scripts/check_gpu.py"
