CREATE TABLE categories (
    category_id TEXT PRIMARY KEY,
    category_name TEXT NOT NULL UNIQUE
);

CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('cashier', 'inventory_manager', 'analyst')),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category_id TEXT REFERENCES categories (category_id),
    product_price NUMERIC(12, 2) NOT NULL CHECK (product_price >= 0),
    product_expiry DATE,
    quantity INTEGER NOT NULL DEFAULT 0 CHECK (quantity >= 0),
    version INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE stock_movements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    occurred_at TEXT NOT NULL,
    movement_type TEXT NOT NULL CHECK (movement_type IN ('SALE', 'RESTOCK', 'WRITE_OFF', 'IMPORT')),
    product_id TEXT NOT NULL REFERENCES products (product_id),
    product_name TEXT,
    category_name TEXT,
    quantity_change INTEGER NOT NULL,
    quantity_before INTEGER NOT NULL CHECK (quantity_before >= 0),
    quantity_after INTEGER NOT NULL CHECK (quantity_after >= 0),
    unit_price NUMERIC(12, 2),
    total_value NUMERIC(14, 2),
    event_date DATE,
    actor_user_id INTEGER NOT NULL REFERENCES users (id),
    actor_username TEXT NOT NULL
);

CREATE INDEX ix_stock_movements_product_occurred_at ON stock_movements (product_id, occurred_at);

CREATE TABLE sales_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_on DATE NOT NULL,
    category TEXT NOT NULL,
    product_name TEXT NOT NULL,
    sales NUMERIC(14, 2) NOT NULL
);

CREATE INDEX ix_sales_history_series ON sales_history (category, product_name, observed_on);
