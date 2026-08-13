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

streamlit run app.py
```

The app is then available on <http://localhost:8501>. Sign in with the account you just created.

Notes:

- `create_user` prompts for the password. Set `INVENTORY_NEW_USER_PASSWORD` to run it unattended.
  Passwords must be at least 8 characters and are stored as bcrypt hashes.
- Seeding requires an inventory-manager account because the opening balances are recorded as ledger
  movements, and every movement must name a real actor.
- Seeding is idempotent: re-running it leaves an already-populated database untouched.
- Add the forecasting extra when you want the demand-forecasting tab to train a model:
  `pip install -e ".[forecast]" -c requirements.lock`.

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

`INVENTORY_DATA_DIR` is gitignored. Nothing the application does at runtime writes to a tracked file.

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
```

The suite covers the pure domain logic, the repository primitives, each service, role enforcement,
seed import, ledger reconciliation and concurrent stock operations. It runs on every push and pull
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
  forecasting/                    Keras model construction and training
  ui/                             Streamlit screens
scripts/                          create_user, seed_from_csv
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
