# Epilessia — backend

API **FastAPI + PyTorch** per il rilevamento (*detection*) e la previsione (*prediction*) di crisi epilettiche.
Porting in Python del progetto MATLAB [Detection-and-prediction-of-epilepsy](https://github.com/Ennio28/Detection-and-prediction-of-epilepsy).
La UI React e' nel repo **epilessia-frontend**.

Classifica ogni vettore di 29 feature EEG (1 al secondo) in **interictale / pre-ictale / ictale** e calcola
TP/TN/FP/FN, sensibilita', specificita' e AUC per predizione (pre-ictale) e detection (ictale).

> Strumento didattico/di ricerca: non e' un dispositivo medico.

## Avvio

Serve Python 3.12.

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Frontend in sviluppo (proxy su :8000): vedi il README del repo frontend. In alternativa clona il frontend **accanto** a
questa cartella con il nome `frontend` ed esegui `npm run build`: il backend servira' `../frontend/dist` su http://localhost:8000.

## Dataset

Metti i file `.mat` (variabili `FeatVectSel` N×29 e `Trg` N×1 di 0/1) in `data/` (es. `54802.mat`) oppure caricali dalla UI.
Sono supportati anche i `.mat` MATLAB v7.3 (serve `h5py`). Il dataset **Synthetic demo** e' sempre disponibile.

Con almeno due pazienti compare anche il dataset **All patients** (id `all`): ogni paziente viene diviso nel tempo
per conto suo (fit | validazione | test) e normalizzato sul proprio blocco di fit (mediana/MAD), poi si concatenano
tutti i fit, tutte le validazioni e tutti i test. Il test contiene quindi la parte finale di ogni paziente.

La cartella `data/` non e' versionata: i file possono contenere dati sanitari.

## Reti

Multilayer (29-25-3), layer-recurrent con ritardi 1:2 (10 neuroni), CNN (input 29×29), LSTM (75 unita'),
due autoencoder sparsi + softmax con fine tuning. Le reti addestrate sono salvate in `saved_models/<dataset>/`
e "Test" usa l'ultima salvata.

## API

| Rotta | Descrizione |
|---|---|
| `GET /api/datasets`, `POST /api/datasets` | elenco e upload `.mat` |
| `GET /api/models?dataset=` | reti salvate per un dataset |
| `POST /api/train` | avvia un addestramento in background (restituisce un job) |
| `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel` | avanzamento, loss, risultato; annullamento |
| `POST /api/test` | testa una rete salvata |
| `GET /api/runs`, `GET\|DELETE /api/runs/{id}`, `DELETE /api/runs` | storico |
| `GET /api/health` | stato del servizio |
| `/api/pg/*` | archivio PostgreSQL opzionale (vedi sotto) |

Documentazione interattiva su http://localhost:8000/docs.

## Storico (SQLite)

Ogni addestramento e ogni test sono salvati in `epilessia.db` (metriche, parametri, durata, timeline vero/predetto e curva
di loss). Il file si puo' cancellare in qualsiasi momento: le reti restano in `saved_models/`.

## PostgreSQL (opzionale)

Un archivio aggiuntivo per storico, reti addestrate e dataset. Non e' richiesto per usare l'app.

```bash
docker compose up -d                 # PostgreSQL 16 su 127.0.0.1:5432 (credenziali di sviluppo)
curl localhost:8000/api/pg/health
curl -X POST localhost:8000/api/pg/sync   # copia in PostgreSQL storico, reti e dataset locali
```

Se il server non e' raggiungibile le rotte `/api/pg/*` rispondono 503. L'URL si cambia con `EPILESSIA_PG_URL`.

## Configurazione

| Variabile | Default |
|---|---|
| `EPILESSIA_DATA_DIR` | `data/` |
| `EPILESSIA_MODELS_DIR` | `saved_models/` |
| `EPILESSIA_DB` | `epilessia.db` |
| `EPILESSIA_PG_URL` | `postgresql://epilessia:epilessia@127.0.0.1:5432/epilessia` |

## Test

```bash
python -m pytest        # dati, metriche, training delle 5 reti, db, API
```

I test usano cartelle e database temporanei: non toccano dataset, reti salvate e storico reali. I test PostgreSQL vengono
saltati a meno di impostare `EPILESSIA_PG_TEST_URL` su un database **usa e getta** (le tabelle `pg_*` vengono svuotate a ogni test),
per esempio quello di `docker-compose.yml`.

## Differenze rispetto all'originale MATLAB

- **Ottimizzatore**: Adam al posto di Levenberg-Marquardt / SCG / sgdm; epoche configurabili (default 50 invece di 1000).
- **Reti pre-addestrate**: i `.mat` di MATLAB non sono utilizzabili in PyTorch; le reti vanno addestrate.
- **Post-ictale**: nel codice MATLAB (`indexing_target.m`) i 300 punti post-ictali finiscono nella classe ictale,
  mentre il report dice che sono interictali. Qui segue il report.
- **Bilanciamento**: gli interictali del training sono presi a intervalli regolari invece dei primi N.
- **Pesi dell'errore** (Prediction ×2 / Detection ×18) solo per le reti multilayer, come nell'originale.
- La LSTM, come nell'originale, vede sequenze di lunghezza 1 (`SEQ_LEN` in `models.py`).

| MATLAB | Python |
|---|---|
| `indexing_target.m`, `loadDataset.m` | `app/data.py` |
| `train_NN.m` (5 reti) | `app/models.py`, `app/pipeline.py` |
| `test_NN.m` (metriche, modo Point/Group) | `app/pipeline.py` |
