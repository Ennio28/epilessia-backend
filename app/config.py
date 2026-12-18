import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Le cartelle si possono spostare con variabili d'ambiente (usate anche dai test).
DATA_DIR = Path(os.environ.get("EPILESSIA_DATA_DIR", ROOT / "data"))            # <id>.mat con FeatVectSel e Trg
MODELS_DIR = Path(os.environ.get("EPILESSIA_MODELS_DIR", ROOT / "saved_models"))  # <dataset>/<rete>.pt
DB_PATH = Path(os.environ.get("EPILESSIA_DB", ROOT / "epilessia.db"))           # storico addestramenti e test
# Archivio PostgreSQL locale (vedi docker-compose.yml): storico, reti e dataset.
PG_URL = os.environ.get("EPILESSIA_PG_URL", "postgresql://epilessia:epilessia@127.0.0.1:5432/epilessia")
FRONTEND_DIST = ROOT.parent / "frontend" / "dist"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 600 * 1024 * 1024
