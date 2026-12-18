# Epilessia backend

API FastAPI + PyTorch per rilevare (*detection*) e prevedere (*prediction*) crisi epilettiche da vettori di 29 feature EEG
(1 al secondo), classificati in interictale / pre-ictale / ictale. Porting del progetto MATLAB
`Detection-and-prediction-of-epilepsy`. La UI e' nel repo separato `epilessia-frontend`.

## Comandi

```bash
uv sync                                            # Python 3.12 (.python-version) + dipendenze da uv.lock
uv run uvicorn app.main:app --port 8000            # API + UI se frontend/dist esiste
uv run pytest                                      # ~20 s; usa cartelle e db temporanei
docker compose up -d --build                       # API + PostgreSQL in container
```

`torch` e' pesante: l'installazione richiede tempo. Eseguire sempre `uv run pytest` dopo modifiche a `app/` e prima di chiudere un lavoro.

## Struttura (`app/`)

- `main.py` — API REST: dataset, `/api/train` (job in background), `/api/test`, `/api/runs`, `/api/jobs`, `/api/health`; serve `frontend/dist`.
- `data.py` — lettura `.mat` (anche v7.3 con `h5py`), indicizzazione dei target, dataset sintetico, split.
  Il dataset virtuale `all` (`COMBINED_ID`) non e' una serie unica: usare sempre `split_dataset()`, mai `load_dataset("all")`.
  `dataset_info` e' in cache per (id, mtime).
- `features.py` — feature di contesto temporale. `models.py` — le 5 reti. `pipeline.py` — training, test, metriche (Point/Group).
- `versions.py` — versioni delle reti: `<rete>.pt` = corrente, precedenti in `.versions/<rete>/<versione>.pt` + sidecar `.json` (etichetta/note); scrittura atomica sotto lock, cache dei metadati, attribuzione dei run dello storico alle versioni.
- `jobs.py` — gestore dei training in background (stato, avanzamento, annullamento).
- `db.py` — storico SQLite (`epilessia.db`). `pgdb.py` + `pg_api.py` — archivio **opzionale** PostgreSQL su `/api/pg/*`.
- `config.py` — percorsi e variabili d'ambiente.

## Configurazione

| Variabile | Default | Uso |
|---|---|---|
| `EPILESSIA_DATA_DIR` | `data/` | file `<id>.mat` (`FeatVectSel` N×29, `Trg` N×1 di 0/1) |
| `EPILESSIA_MODELS_DIR` | `saved_models/` | reti addestrate `<dataset>/<rete>.pt` |
| `EPILESSIA_DB` | `epilessia.db` | storico SQLite |
| `EPILESSIA_PG_URL` | `postgresql://epilessia:epilessia@127.0.0.1:5432/epilessia` | PostgreSQL (`docker compose up -d`) |
| `EPILESSIA_PG_TEST_URL` | — | abilita i test PostgreSQL: **deve essere un database usa e getta** (le tabelle `pg_*` vengono svuotate) |

`FRONTEND_DIST` e' `../frontend/dist`: il repo frontend va clonato accanto a questo con il nome `frontend`.
Il CORS consente solo `localhost:5173` / `127.0.0.1:5173` (dev server Vite).

## Convenzioni e scelte da non "correggere"

- Messaggi d'errore dell'API e commenti in italiano; i nomi nel JSON e nelle rotte sono in inglese e usati dal frontend:
  cambiare un campo o una rotta richiede di aggiornare `frontend/src/api.ts`.
- I test non devono mai toccare dati reali: `tests/conftest.py` sposta data/models/db in una cartella temporanea
  **prima** di importare l'app. Non importare `app` prima di quel punto.
- Differenze volute rispetto al MATLAB: Adam al posto di Levenberg-Marquardt/SCG, epoche configurabili (default 50),
  reti da riaddestrare (i `.mat` MATLAB non si caricano in PyTorch), post-ictale come nel report (interictale, non ictale come
  nel codice MATLAB), interictali di training presi a intervalli regolari, pesi dell'errore (Prediction ×2 / Detection ×18)
  solo per le reti multilayer, LSTM con sequenze di lunghezza 1 (`SEQ_LEN`).
- PostgreSQL non e' richiesto: `psycopg` e' importato solo all'uso e, se il server non risponde, `/api/pg/*` risponde 503.
  Reti e dataset vi sono salvati come `bytea` (limite 1 GB per valore).
- Se il salvataggio nello storico fallisce, il risultato di training/test non va perso (vedi `_record` in `main.py`).

## Dati e git

Repo **privato** su GitHub `Ennio28/epilessia-backend` (account personale, non quello aziendale).
L'identita' e' impostata **solo a livello di repo** (`Ennio28`, email noreply GitHub): non cambiare `user.email`
e non usare quella aziendale, che e' quella globale. Per `gh` usare l'host `github.com`.

`data/` (~440 MB di EEG), `saved_models/`, `*.db`, `.venv/` sono in `.gitignore` e **non vanno mai committati**: i `.mat`
possono essere dati sanitari. Per condividere dati di esempio usare file piccoli, fittizi o anonimizzati, in una cartella dedicata
fuori dal `.gitignore` (non `data/`). Le credenziali di `docker-compose.yml` sono solo per sviluppo locale (porta legata a 127.0.0.1).
