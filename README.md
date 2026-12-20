# Epilessia — backend

API **FastAPI + PyTorch** per il rilevamento (*detection*) e la previsione (*prediction*) di crisi epilettiche.
Porting in Python del progetto MATLAB [Detection-and-prediction-of-epilepsy](https://github.com/Ennio28/Detection-and-prediction-of-epilepsy).
La UI React e' nel repo **epilessia-frontend**.

Classifica ogni vettore di 29 feature EEG (1 al secondo) in **interictale / pre-ictale / ictale** e calcola
TP/TN/FP/FN, sensibilita', specificita' e AUC per predizione (pre-ictale) e detection (ictale).

> Strumento didattico/di ricerca: non e' un dispositivo medico.

## Avvio

Serve [uv](https://docs.astral.sh/uv/) (installa da solo Python 3.12 e le dipendenze).

```bash
uv run uvicorn app.main:app --port 8000
```

Con Docker (API + PostgreSQL; i `.mat` si leggono da `./data`):

```bash
docker compose up -d --build
```

Frontend in sviluppo (proxy su :8000): vedi il README del repo frontend. In alternativa clona il frontend **accanto** a
questa cartella con il nome `frontend` ed esegui `npm run build`: il backend servira' `../frontend/dist` su http://localhost:8000.

## Dataset

Un dataset e' la registrazione EEG di **un paziente**, gia' ridotta a un vettore di feature al secondo. I dati vengono dal
database europeo EPILEPSIAE.

### File `.mat`

Metti i file in `data/` (es. `data/54802.mat`) oppure caricali dalla UI. Il nome del file e' l'id del dataset
(`[A-Za-z0-9_-]`, max 40 caratteri; `synthetic` e `all` sono riservati). Ogni file contiene due variabili:

| Variabile | Forma | Contenuto |
|---|---|---|
| `FeatVectSel` | N×29 | una riga per secondo, una colonna per feature. Se arriva 29×N viene trasposta da sola |
| `Trg` | N×1 | `1` mentre la crisi e' in corso (**ictale**), `0` altrove. Contiene solo 0 e 1 e almeno una crisi |

Sono supportati anche i `.mat` MATLAB v7.3 (serve `h5py`). Il caricamento rifiuta file con forme diverse, NaN/Inf o senza
crisi (`app/data.py`, `read_mat`).

### Le 29 feature

Sono potenze spettrali normalizzate (media nulla, varianza unitaria) di **un solo canale EEG
intracranico** posto sul focus epilettico. Ogni vettore viene da una finestra di 2 s con il 50% di sovrapposizione, quindi
si ottiene **1 vettore al secondo**. Le 29 bande, in Hz, coprono 0,5-512 Hz:

`0,5-3` · `3-5` · `5-8` · `8-10` · `10-12` · `12-14` · `14-16` · `16-18` · `18-22` · `22-26` · `26-30` · `30-35` · `35-40` ·
`40-48` · `52-60` · `60-70` · `70-80` · `80-90` · `90-98` · `102-125` · `125-148` · `152-175` · `175-198` · `202-248` ·
`252-298` · `302-348` · `352-398` · `402-512` · `0,5-512` (banda totale). Le feature sono state estratte da Mojtaba Bandarabadi.

Il backend non dipende dall'ordine delle colonne di `FeatVectSel`: le tratta come 29 feature anonime.

### Le tre classi

Il backend ricava la classe di ogni secondo da `Trg` (`index_target`, `app/data.py`). Gli indici sono 0-based; in MATLAB erano 1-3.

| Classe | Indice | Quali secondi |
|---|---:|---|
| interictale | 0 | tutto il resto, **compresi i 300 s dopo ogni crisi** (post-ictale) |
| pre-ictale | 1 | i 900 s (15 min) che precedono l'inizio di ogni crisi |
| ictale | 2 | i secondi con `Trg = 1` |

Se due crisi sono vicine, l'ictale ha la precedenza sul pre-ictale. L'interictale e' oltre il 90% dei punti, quindi le classi
sono molto sbilanciate.

### Pazienti

I quattro pazienti usati finora (`data/` non e' versionata, vedi sotto). Ore e numero di crisi coincidono con quanto
misurato dal backend (vedi la tabella della relazione piu' sotto).

| Paziente | Registrazione | Crisi | Tipo di crisi |
|---|---:|---:|---|
| 44202 | 170,6 h | 22 | CP 19, UC 3 |
| 54802 | 142,0 h | 31 | SP 25, SG 6 |
| 63502 | 118,9 h | 19 | CP 15, UC 4 |
| 112502 | 155,0 h | 14 | CP 4, SP 4, UC 6 |

CP = parziale complessa, SP = parziale semplice, SG = secondariamente generalizzata, UC = non classificata.

### Dataset speciali

- **Synthetic demo** (`synthetic`): sempre disponibile, per chi non ha i dati EPILEPSIAE. Genera 14 crisi (durata 45-130 s,
  intervalli di 2200-4200 s) con 29 feature "tipo spettro", deriva nel pre-ictale e variazione nell'ictale (`make_synthetic`).
- **All patients** (`all`): compare con almeno due pazienti. Ogni paziente viene diviso nel tempo per conto suo (fit |
  validazione | test) e normalizzato sul proprio blocco di fit (mediana/MAD), poi si concatenano tutti i fit, tutte le
  validazioni e tutti i test. Il test contiene quindi la parte finale di ogni paziente. Non e' una serie unica: il backend
  tiene i punti d'inizio di ogni paziente (`Split.starts`) perche' contesto temporale, finestre e smoothing non attraversino il
  confine tra due pazienti (le feature di contesto a cavallo della giunzione sono pero' ancora contaminate, vedi la relazione).

`GET /api/datasets` restituisce, per ognuno, `id`, `name`, `source` (`synthetic` / `file` / `combined`) e le statistiche
`samples`, `seizures`, `hours` e `class_counts` (secondi per classe); per `all` anche l'elenco `patients`.

### Split fit / validazione / test

Ogni registrazione e' divisa in **blocchi cronologici** (`make_split`): niente rimescolamento, perche' passato e futuro non
devono mischiarsi. Due modalita' (`split`):

| Modalita' | Come taglia | Note |
|---|---|---|
| `seizures` (default di `POST /api/train`) | confini scelti per numero di crisi (25% al test, 20% delle restanti alla validazione, almeno una per blocco) | ogni taglio cade tra due crisi; il test arriva a fine registrazione; con meno di 3 crisi ricade su `time` |
| `time` (come l'originale MATLAB) | 75% iniziale per il training, di cui l'ultimo 20% e' validazione; 25% finale test | i dati dopo l'ultimo post-ictale vengono scartati; validazione e test possono non avere crisi |

Con `balance` il **fit** contiene tutti i secondi "di crisi" (pre-ictale, ictale e i 300 s post-ictali) piu' un ugual numero
di interictali presi a intervalli regolari; validazione e test non vengono mai bilanciati.

La cartella `data/` non e' versionata: i file possono contenere dati sanitari.

## Reti

Multilayer (29-25-3), layer-recurrent con ritardi 1:2 (10 neuroni), CNN (input 29×29), LSTM (75 unita'),
due autoencoder sparsi + softmax con fine tuning. Le reti addestrate sono salvate in `saved_models/<dataset>/`
e "Test" usa l'ultima salvata.

**Versioni**: `<dataset>/<rete>.pt` e' sempre la versione *corrente*. Un nuovo training non la sovrascrive: la archivia in
`<dataset>/.versions/<rete>/<versione>.pt`. La versione e' un id derivato da `trained_at` (`20261218T110316Z`, UTC; `-2`, `-3`... se
collide). Etichetta e note stanno in `<versione>.json` accanto al `.pt` (non nel db, che si puo' cancellare). PostgreSQL conserva
solo la corrente.

## API

| Rotta | Descrizione |
|---|---|
| `GET /api/datasets`, `POST /api/datasets` | elenco e upload `.mat` |
| `GET /api/models?dataset=` | reti salvate (correnti) per un dataset |
| `GET /api/saved?dataset=&versions=current\|all` | reti salvate con architettura, strati, impostazioni e ultimi risultati; `all` = tutte le versioni |
| `PATCH /api/models/{dataset}/{rete}/{versione}` | etichetta e note di una versione |
| `DELETE /api/models/{dataset}/{rete}[/{versione}]` | cancella la corrente (promuove la piu' recente archiviata) o una versione |
| `POST /api/train` | avvia un addestramento in background (restituisce un job). Opzioni di ottimizzazione facoltative: `weight_decay`, `schedule`, `patience`, `noise`, `seed`. `409` (con header `X-Job-Id`) se la stessa rete e' gia' in coda o in corso |
| `GET /api/train/defaults` | impostazioni di ottimizzazione consigliate per ogni rete (usate se la richiesta le omette) |
| `GET /api/jobs?active=true` | job noti senza curva di loss ne' risultato (per riprendere l'avanzamento dopo un ricaricamento) |
| `GET /api/jobs/{id}?history=false`, `POST /api/jobs/{id}/cancel` | avanzamento (epoca, loss, posizione in coda, early stopping), risultato; annullamento (subito, se in coda) |
| `POST /api/test` | testa una rete salvata (`version` opzionale, default la corrente) |
| `GET /api/runs`, `GET\|DELETE /api/runs/{id}`, `DELETE /api/runs` | storico |
| `GET /api/health` | stato del servizio |
| `/api/pg/*` | archivio PostgreSQL opzionale (vedi sotto) |

Documentazione interattiva su http://localhost:8000/docs.

## Storico (SQLite)

Ogni addestramento e ogni test sono salvati in `epilessia.db` (metriche, parametri, durata, versione della rete usata, timeline
vero/predetto e curva di loss). I run precedenti alle versioni (`model_version` nullo) sono attribuiti a una versione in base
all'intervallo di tempo. Il file si puo' cancellare in qualsiasi momento: le reti restano in `saved_models/`.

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
uv run pytest           # dati, metriche, training delle 5 reti, db, API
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

---

## Relazione di analisi (dicembre 2026)

Analisi del backend sui dati reali dei 4 pazienti in `data/` (112502, 44202, 54802, 63502) e sul dataset sintetico.
Tutte le prove sono state eseguite con reti e storico in cartelle temporanee: `saved_models/` ed `epilessia.db` non
sono stati toccati. Gli script sono in `../_lab/` (fuori dai repo): `profile_data.py`, `timing.py`, `combined_check.py`.

### 1. Dati e split

| Dataset | Ore | Vettori | Usati | Crisi | Crisi fit / val / test |
|---|---:|---:|---:|---:|---|
| synthetic | 13,8 | 49.505 | 48.305 | 14 | 7 / 3 / 4 |
| 112502 | 155,0 | 557.853 | 305.959 | 14 | 12 / **0** / 2 |
| 44202 | 170,6 | 614.300 | 542.004 | 22 | 13 / 4 / 5 |
| 54802 | 142,0 | 511.213 | 507.525 | 31 | 17 / 3 / 11 |
| 63502 | 118,9 | 428.135 | 424.870 | 19 | 5 / 6 / 8 |
| all (nuovo) | 586,5 | — | 1.780.358 | 86 | 47 / 13 / 26 |

"Usati" sono i vettori fino a 300 s dopo l'ultima crisi: il resto viene scartato da `make_split`.

Osservazioni:

- **Lo split e' a tempo, non a crisi** (75% training di cui l'ultimo 20% validazione, 25% test). Su **112502 la validazione
  non contiene nessuna crisi**: l'early stopping sceglie la rete che predice meglio i soli interictali e la calibrazione della
  soglia non ha nulla da calibrare (restituisce offset nulli), ma i metadati della rete riportano comunque `calibrated: true`.
  Su 63502 il fit vede solo 5 crisi su 19; su 112502 il test ne ha solo 2, quindi le sue metriche sono molto instabili.
- **Su 112502 si scarta il 45% della registrazione** (circa 70 ore dopo l'ultima crisi). Sono dati interictali utili proprio
  per stimare i falsi allarmi nel test.

### 2. Prestazioni delle reti (prova rapida)

Paziente 54802 (11 crisi nel test), opzioni di default (contesto temporale e calibrazione attivi, nessun bilanciamento,
modo Point), **solo 2 epoche**: e' una misura dei tempi e un primo segnale, non una valutazione definitiva.
Il tempo comprende caricamento, preprocessing, 2 epoche e valutazione.

| Rete | Tempo | Pre-ictale sens. | spec. | AUC | Ictale sens. | spec. | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multilayer | 7,9 s | 0,13 | 0,89 | 0,44 | 0,00 | 1,00 | 0,94 |
| Layer-recurrent (delays) | 25,0 s | 0,56 | 0,46 | 0,53 | 0,00 | 1,00 | 0,84 |
| CNN | 3,5 s | 0,34 | 0,66 | 0,49 | 1,00 | 0,89 | 1,00 |
| LSTM | 12,3 s | 0,46 | 0,60 | 0,61 | 0,78 | 0,97 | 0,95 |
| Autoencoder | 12,6 s | 0,00 | 1,00 | 0,56 | 0,90 | 0,87 | 0,94 |

Dataset `all`, Multilayer, 2 epoche (23 s): pre-ictale 0,64 / 0,43 / AUC 0,55; ictale 0,00 / 1,00 / AUC 0,84.

Osservazioni:

- **Detection buona, prediction quasi casuale.** L'AUC ictale e' 0,84-1,00, quella pre-ictale 0,44-0,61 (0,5 = caso).
  Va confermato con training completi (50+ epoche), ma e' coerente con la difficolta' nota della previsione.
- **AUC alta ma sensibilita' zero** (Multilayer e delays sull'ictale): la rete ordina bene i punti ictali, ma la regola di
  decisione (argmax + offset calibrati) non li sceglie mai. E' un problema di soglia, non di capacita' di distinguere:
  la calibrazione attuale (offset in ±3 deviazioni standard, ottimizzati sulla balanced accuracy) non basta per classi
  cosi' rare.
- **La CNN non e' confrontabile con le altre**: viene valutata solo su finestre di 29 s con etichetta omogenea e senza
  sovrapposizione, quindi le transizioni (dove si sbaglia di piu') sono escluse. Il suo AUC ictale 1,00 va letto cosi'.
- **Costo**: 2-12 s per epoca su un paziente (la rete con ritardi e' la piu' lenta: ciclo Python su 256 passi), circa 10 s
  per epoca sul dataset `all`. Un confronto completo (5 reti × 5 dataset × alcune opzioni, 50 epoche) richiede ore.

### 3. Altri problemi trovati nel codice

- **`GET /api/datasets` rileggeva tutti i `.mat` a ogni chiamata**: la cache di `load_dataset` ha 4 posti e i dataset sono 5,
  quindi con accesso ciclico non c'era mai un hit (0 su 10). Circa 2,4 s e 440 MB letti a ogni apertura della UI. *Corretto.*
- **Lo storico registrava i test con il flag `balance` della richiesta** invece di quello con cui la rete era stata addestrata.
  Le reti sono salvate per (dataset, rete), quindi il flag nella richiesta di test non cambia nulla. *Corretto.*
- **Modo Group non causale**: un punto e' confermato se 9 dei 10 punti *successivi* concordano. In tempo reale equivale a un
  ritardo di circa 9 s sull'allarme; va bene se lo si dichiara, ma non e' un filtro sul passato.
- **Rete con ritardi + bilanciamento**: con `balance` le righe di training non sono contigue, ma la rete ricorrente le legge
  come una serie unica e vede salti temporali artificiali.
- **Upload**: `read_mat` gira dentro un endpoint `async` e blocca il server durante la validazione di file grandi (minore).

### 4. Modifiche fatte

- **Dataset combinato `all`** ("All patients"): ogni paziente viene diviso nel tempo per conto suo e normalizzato sul proprio
  blocco di fit (mediana/MAD), poi si concatenano tutti i fit, tutte le validazioni e tutti i test. Nessun dato futuro di un
  paziente entra nel training e il test contiene la parte finale di ognuno. Su questi dati: 86 crisi, 47 / 13 / 26.
  Limite noto: le feature di contesto (media 30 s, deriva 30 min) si calcolano anche a cavallo tra due pazienti, quindi i primi
  30 minuti dopo ogni giunzione sono leggermente contaminati.
- **Cache di `dataset_info` per (id, mtime)**: l'elenco dei dataset passa da circa 2,4 s per chiamata a circa 0 s dopo la prima.
- **Storico dei test** con il bilanciamento effettivo della rete.
- Frontend (repo separato): tolto dalla pagina Test l'interruttore "Balanced training set", che non aveva effetto;
  aggiunta la descrizione del dataset combinato nella pagina Dataset.
- Test: `tests/test_combined.py` (9 test) e un test in `test_api.py`. Suite: 114 passati, 5 saltati (PostgreSQL).

### 5. Prossimi passi consigliati

In ordine di impatto atteso:

1. **Split per crisi**: tagliare fit / validazione / test tra una crisi e l'altra (fuori dalle zone pre/post-ictali) in base al
   numero di crisi, garantendo almeno una crisi in validazione e in test.
2. **Regola di decisione**: soglie per classe sulle probabilita' (uno-contro-tutti) al posto di argmax + offset, e
   **smoothing causale** dei punteggi (media sugli ultimi 30-60 s) prima della soglia.
3. **Metriche per evento**, standard nella letteratura sulla previsione: percentuale di crisi con almeno un allarme nei 15 min
   precedenti, falsi allarmi per ora, anticipo medio. Le metriche per punto attuali non dicono quante crisi sono state
   previste ne' quanti falsi allarmi arrivano in un'ora, che e' cio' che conta per un sistema di allerta.
4. **Usare nel test anche i dati dopo l'ultima crisi**, per stimare meglio i falsi allarmi.
5. **LSTM su sequenze vere** (es. 30-60 s) invece che di lunghezza 1: oggi la LSTM equivale a una rete feed-forward.
   E' una differenza voluta rispetto al MATLAB, quindi va proposta come opzione e non come correzione.
6. **Valutazione completa**: 5 reti × 5 dataset con 50 epoche, con e senza contesto e calibrazione, ripetuta su piu' seed.
7. Nel dataset `all`, calcolare le feature di contesto separatamente per ciascun paziente.

## Miglioramento dell'addestramento (screening A/B)

Punto di partenza (vedi sopra): detection buona (AUC ictale ~0,9), prediction vicina al caso (AUC pre-ictale 0,4-0,65) e
la rete migliore in validazione e' spesso quella delle prime 1-3 epoche: le reti memorizzano le poche crisi di training.
Ho aggiunto come opzioni di `TrainOptions` (tutte disattivate di default tranne l'early stopping): weight decay (AdamW),
learning rate a coseno, early stopping con `patience`, rumore gaussiano sugli input, `seed`, clipping del gradiente per
LSTM e rete con ritardi. Misurate con `_lab/tune.py`: 4 pazienti (44202, 54802, 63502, 112502) x Multilayer / LSTM /
Autoencoder x 2 seed, 20 epoche, bilanciato, confronto **appaiato** con la base (stesso paziente, rete e seed).
Screening completo (168 run, 8 coppie per ogni caso). Sono medie su pochi run con pochissime crisi nel test: le differenze
piccole (< 0,02) non sono distinguibili dal rumore.

| Opzione | Delta AUC pre-ictale | Delta AUC ictale | Tempo |
|---|---:|---:|---|
| weight decay 0,01 / 0,1 | da -0,02 a 0,00 | da -0,01 a 0,00 | invariato |
| rumore sugli input 0,3 | -0,08 (Multilayer), -0,05 (LSTM), 0,00 (AE) | da -0,00 a +0,02 | invariato |
| coseno + wd + rumore (combinazioni) | da -0,03 a -0,07 | da -0,00 a +0,01 | invariato |
| early stopping (patience 6) | da -0,01 a 0,00 | da -0,01 a 0,00 | meno epoche (su 20 epoche il risparmio e' piccolo) |

Conclusione onesta: **le regolarizzazioni non migliorano la generalizzazione** (a un primo sguardo sui dati non appaiati
sembrava di si': era rumore dovuto a sottoinsiemi diversi). Il limite non e' l'ottimizzazione ma l'informazione: poche
crisi per paziente e un pre-ictale poco separabile. Per questo il default consigliato e' solo l'**early stopping**
(`patience=8`), che lascia la qualita' invariata e accorcia i training (soprattutto la rete con ritardi). Le altre
opzioni restano disponibili (UI: "Advanced") per chi vuole sperimentare. Direzioni piu' promettenti, non provate qui:
feature di contesto piu' lunghe, valutazione a validazione incrociata per crisi, training su piu' pazienti.

Esperienza d'uso: il risultato di un training contiene ora `training` (epoche eseguite, epoca tenuta, early stopping),
`validation` (AUC sul blocco di validazione, da confrontare col test per riconoscere l'overfitting) e `warnings`
(es. meno di 5 crisi nel test); i job espongono epoca, loss, posizione in coda e si possono elencare e riprendere.

## Licenza

[Apache License 2.0](LICENSE). Il copyright resta dell'autore (Ennio28): il codice si puo' usare e modificare,
mantenendo l'avviso di copyright e la licenza e indicando le modifiche apportate.
