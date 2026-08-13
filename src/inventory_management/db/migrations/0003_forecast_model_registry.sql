CREATE TABLE forecast_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    product_name TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'current' CHECK (status IN ('current', 'superseded')),
    horizon INTEGER NOT NULL CHECK (horizon >= 1),
    window_size INTEGER NOT NULL CHECK (window_size >= 1),
    feature_set TEXT NOT NULL,
    train_start DATE NOT NULL,
    train_end DATE NOT NULL,
    observation_count INTEGER NOT NULL CHECK (observation_count >= 1),
    scaler_params TEXT NOT NULL,
    hyperparameters TEXT NOT NULL,
    interval_residuals TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    code_version TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    actor_user_id INTEGER NOT NULL REFERENCES users (id),
    actor_username TEXT NOT NULL,
    UNIQUE (category, product_name, version)
);

CREATE INDEX ix_forecast_models_series_status ON forecast_models (category, product_name, status);

CREATE TABLE forecast_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL REFERENCES forecast_models (id) ON DELETE CASCADE,
    estimator TEXT NOT NULL,
    fold_index INTEGER,
    train_end DATE,
    test_start DATE,
    test_end DATE,
    rmse NUMERIC(14, 4) NOT NULL,
    mae NUMERIC(14, 4) NOT NULL,
    mape NUMERIC(14, 4),
    sample_count INTEGER NOT NULL CHECK (sample_count >= 1),
    UNIQUE (model_id, estimator, fold_index)
);

CREATE INDEX ix_forecast_evaluations_model ON forecast_evaluations (model_id, estimator);

CREATE UNIQUE INDEX ux_forecast_evaluations_aggregate
    ON forecast_evaluations (model_id, estimator) WHERE fold_index IS NULL;
