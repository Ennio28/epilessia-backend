"""Le cartelle e il db vengono spostati in una directory temporanea PRIMA di importare
l'app, cosi' i test non toccano i dataset, le reti salvate e lo storico reali."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="epilessia-tests-"))
os.environ["EPILESSIA_DATA_DIR"] = str(_TMP / "data")
os.environ["EPILESSIA_MODELS_DIR"] = str(_TMP / "models")
os.environ["EPILESSIA_DB"] = str(_TMP / "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.io as sio  # noqa: E402

from app import config, data  # noqa: E402


@pytest.fixture(scope="session")
def small():
    """Dataset sintetico piccolo (4 crisi) condiviso da tutti i test."""
    return data.make_synthetic(seed=3, n_seizures=4)


@pytest.fixture(autouse=True)
def clean_state():
    """Ogni test parte senza reti salvate, upload e storico."""
    import shutil

    for d in (config.DATA_DIR, config.MODELS_DIR):
        for child in d.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    config.DB_PATH.unlink(missing_ok=True)
    from app import versions

    versions.clear_cache()
    yield


@pytest.fixture
def mat_file(tmp_path, small):
    feats, trg = small
    path = tmp_path / "99001.mat"
    sio.savemat(path, {"FeatVectSel": feats.astype(np.float64), "Trg": trg.reshape(-1, 1).astype(np.float64)})
    return path
