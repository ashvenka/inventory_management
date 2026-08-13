# Inventory Management & Demand Forecasting

A Streamlit application for day-to-day inventory operations (billing, restocking, write-offs,
valuation and aging reporting) and product-level demand forecasting.

All state lives in a SQLite database behind a data-access layer. Every stock change is applied in a
single transaction together with an append-only ledger row that records the acting user, so the
ledger always reconciles with the quantity on hand.

## Requirements

- Python 3.11 or 3.12
- A C toolchain is not required; the forecasting model is an optional extra

## Quickstart

```bash
git clone https://github.com/ashvenka/inventory_management.git
cd inventory_management

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -e ".[dev]" -c requirements.lock

cp .env.example .env                  # adjust if you want a different data directory

python -m inventory_management.db.migrations upgrade

python -m scripts.create_user --username morgan --role inventory_manager
python -m scripts.seed_from_csv --as-user morgan

python -m scripts.create_user --username avery --role analyst
python -m scripts.train_forecast --as-user avery --all-products   # optional, needs the extra

streamlit run app.py
```

The app is then available on <http://localhost:8501>. Sign in with the account you just created.

Notes:

- `create_user` prompts for the password. Set `INVENTORY_NEW_USER_PASSWORD` to run it unattended.
  Passwords must be at least 8 characters and are stored as bcrypt hashes.
- Seeding requires an inventory-manager account because the opening balances are recorded as ledger
  movements, and every movement must name a real actor.
- Seeding is idempotent: re-running it leaves an already-populated database untouched.
- Add the forecasting extra when you want to train and serve demand forecasts:
  `pip install -e ".[forecast]" -c requirements.lock`. Without it every other screen still works and
  the forecast section explains what is missing.
- Models are trained offline and registered in the database. The dashboard only ever loads a
  registered version; nothing is trained while a page renders. See "Forecast models" below.

## Roles

Create one account per person with the role that matches their job. Controls that a role may not use
are hidden in the UI *and* refused by the service layer.

| Capability | Cashier | Inventory manager | Analyst |
| --- | :---: | :---: | :---: |
| Browse products and categories | yes | yes | yes |
| Inventory valuation and category summary | yes | yes | yes |
| Record a sale (billing) | yes | no | no |
| Restock products | no | yes | no |
| Write off expired stock | no | yes | no |
| Demand forecasting | no | no | yes |

```bash
python -m scripts.create_user --username casey  --role cashier
python -m scripts.create_user --username avery  --role analyst
```

## Configuration

Settings are read from the environment (or `.env`); see `.env.example`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `INVENTORY_DATA_DIR` | `./var` | Directory holding the SQLite database and runtime state |
| `INVENTORY_SEED_DIR` | `./data/seed` | Read-only seed CSVs |
| `DATABASE_URL` | `sqlite:///${INVENTORY_DATA_DIR}/inventory.db` | Explicit database location |
| `INVENTORY_EXPIRY_THRESHOLD_DAYS` | `30` | Default "nearing expiry" window |
| `INVENTORY_LOW_STOCK_THRESHOLD` | `50` | Default low-stock threshold |
| `INVENTORY_BOOTSTRAP_ADMIN_USERNAME` | unset | Creates this inventory-manager account on first start when no users exist |
| `INVENTORY_BOOTSTRAP_ADMIN_PASSWORD` | unset | Password for the bootstrap account |
| `INVENTORY_FORECAST_EPOCHS` | `100` | Training epochs |
| `INVENTORY_FORECAST_BATCH_SIZE` | `16` | Training batch size |
| `INVENTORY_FORECAST_WINDOW_SIZE` | `12` | Months of history fed to the model |
| `INVENTORY_FORECAST_HORIZON` | `6` | Months forecast ahead |
| `INVENTORY_FORECAST_LSTM_UNITS` | `64` | Width of the recurrent layer |
| `INVENTORY_FORECAST_VALIDATION_SPLIT` | `0.1` | Share of the training window held back during fitting |
| `INVENTORY_FORECAST_TRAIN_FRACTION` | `0.8` | Train/holdout boundary of the simple split |
| `INVENTORY_FORECAST_BACKTEST_FOLDS` | `5` | Rolling-origin backtest folds |
| `INVENTORY_FORECAST_MIN_TRAIN_SEQUENCES` | `12` | Refuse to train below this many sequences |
| `INVENTORY_FORECAST_RANDOM_SEED` | `42` | Seed for reproducible training |
| `INVENTORY_FORECAST_INTERVAL_LOWER` | `0.05` | Lower residual quantile of the prediction interval |
| `INVENTORY_FORECAST_INTERVAL_UPPER` | `0.95` | Upper residual quantile of the prediction interval |
| `INVENTORY_FORECAST_ARTIFACT_DIR` | `${INVENTORY_DATA_DIR}/models` | Where model artefacts are written |

`INVENTORY_DATA_DIR` is gitignored. Nothing the application does at runtime writes to a tracked file.

## Forecast models

Training happens on the command line, never in the dashboard.

```bash
python -m scripts.train_forecast --as-user avery --product "Whole Milk"
python -m scripts.train_forecast --as-user avery --all-products
python -m scripts.train_forecast --as-user avery --category Dairy --horizon 12 --folds 3
```

Ordering is: migrate -> create user -> seed -> train. The account named by `--as-user` needs the
analyst role, and is recorded on the model version.

Each run:

- builds rolling-origin backtest folds over the product's monthly history, so no fold is ever
  scored on data it was trained on;
- scores the candidate model **and** three baselines (naive, seasonal naive, moving average) on the
  identical folds, storing per-fold and aggregate RMSE / MAE / MAPE;
- derives a prediction interval per horizon step from the backtest residuals;
- refits on the full history, writes the artefact under `INVENTORY_FORECAST_ARTIFACT_DIR` and
  registers a new version, marking the previous one superseded.

The registry row carries everything needed to reproduce the run - window, horizon, feature set,
fold count, scaler coefficients, hyperparameters, seed, data window, artefact checksum and the code
version. The forecasting screen loads the current version and shows its provenance, warns when
sales have been recorded after the training window closed, draws the prediction interval as a band
and offers the forecast with lower and upper bounds as a CSV download.

## Docker

```bash
docker build -t inventory-management .
docker run --rm -p 8501:8501 -v inventory-data:/data \
  -e INVENTORY_BOOTSTRAP_ADMIN_USERNAME=morgan \
  -e INVENTORY_BOOTSTRAP_ADMIN_PASSWORD=change-me-please \
  inventory-management
```

Migrations run on start-up. To load the seed data into the container volume:

```bash
docker run --rm -v inventory-data:/data inventory-management \
  python -m scripts.seed_from_csv --as-user morgan
```

## Tests

```bash
pytest                                     # whole suite
pytest --cov=inventory_management           # with coverage
pytest -m "not slow"                        # skip the tests that need the forecasting extra
```

The suite covers the pure domain logic, the repository primitives, each service, role enforcement,
seed import, ledger reconciliation, concurrent stock operations, and the forecast registry. The
baseline, backtest and interval tests deliberately avoid the deep-learning dependency, so they run
everywhere; the end-to-end training test is marked `slow` and skips when it is absent. It runs on every push and pull
request via GitHub Actions.

## Layout

```
app.py                            Streamlit entry point (login gate, tabs)
src/inventory_management/
  config.py                       Settings from the environment
  clock.py                        Single source of "now"
  db/                             Engine, schema migrations, repositories, models
  domain/                         Pure inventory and forecasting logic (no I/O, no UI)
  services/                       Transactional use cases: sales, restock, write-off, seed, reconcile
  auth/                           Password hashing, roles and permissions, authentication
  forecasting/                    Keras model, training pipeline, model registry
  ui/                             Streamlit screens
scripts/                          create_user, seed_from_csv, train_forecast
data/seed/                        Read-only seed CSVs
tests/                            pytest suite
```

## Data model

| Table | Purpose |
| --- | --- |
| `categories` | Product categories |
| `products` | Catalogue with the current quantity on hand and an optimistic-lock version |
| `stock_movements` | Append-only ledger: type, delta, before/after, value, acting user |
| `users` | Application accounts: username, bcrypt hash, role, active flag |
| `sales_history` | Monthly sales observations used by forecasting |
| `forecast_models` | Registered model versions: data window, hyperparameters, artefact, actor |
| `forecast_evaluations` | Backtest scores per fold and in aggregate, for the model and baselines |
| `schema_migrations` | Applied migration versions |

Two invariants are enforced rather than assumed:

- **No lost updates.** Quantities are only ever changed by a relative SQL update guarded by
  `quantity + delta >= 0`, executed inside an immediate transaction. Two concurrent sales of the same
  product both apply; an over-sell fails loudly instead of silently overwriting.
- **The ledger is authoritative.** The quantity change and its ledger row are written in the same
  transaction, and opening balances are imported as ledger rows, so summing the ledger reproduces
  the quantity on hand. `inventory_management.services.reconcile.reconcile_stock` reports any drift.

## Migrations

```bash
python -m inventory_management.db.migrations upgrade   # apply pending migrations
python -m inventory_management.db.migrations status    # list applied/pending versions
```

Migrations are plain SQL files in `src/inventory_management/db/migrations/`, applied in filename
order and recorded in `schema_migrations`. Add a new one by creating `NNNN_description.sql`.
