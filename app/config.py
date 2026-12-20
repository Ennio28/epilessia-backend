import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Legge ``KEY=VALUE`` da ``.env``; le variabili gia' nell'ambiente hanno la precedenza."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(ROOT / ".env")

# Le cartelle si possono spostare con variabili d'ambiente (usate anche dai test).
DATA_DIR = Path(os.environ.get("EPILESSIA_DATA_DIR", ROOT / "data"))            # <id>.mat con FeatVectSel e Trg
MODELS_DIR = Path(os.environ.get("EPILESSIA_MODELS_DIR", ROOT / "saved_models"))  # <dataset>/<rete>.pt (corrente) + <dataset>/.versions/<rete>/<versione>.pt|json
DB_PATH = Path(os.environ.get("EPILESSIA_DB", ROOT / "epilessia.db"))           # storico addestramenti e test
# Archivio PostgreSQL locale (vedi docker-compose.yml): storico, reti e dataset.
PG_URL = os.environ.get("EPILESSIA_PG_URL", "postgresql://epilessia:epilessia@127.0.0.1:5432/epilessia")
# UI compilata servita dall'API: di default quella del repo `frontend`, cambiabile (es. la nuova UI in `../ui/dist`)
FRONTEND_DIST = Path(os.environ.get("EPILESSIA_FRONTEND_DIST", ROOT.parent / "frontend" / "dist"))

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 600 * 1024 * 1024
