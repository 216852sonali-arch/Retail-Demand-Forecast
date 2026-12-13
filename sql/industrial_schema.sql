-- PostgreSQL reference schema for an ERP/WMS-backed deployment.
-- Apply only after mapping source-system identifiers and reviewing retention/security policies.
CREATE TABLE IF NOT EXISTS dim_store (
  store_id TEXT PRIMARY KEY, store_name TEXT NOT NULL, region TEXT, timezone TEXT,
  active BOOLEAN NOT NULL DEFAULT TRUE, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS dim_product (
  product_id TEXT PRIMARY KEY, product_name TEXT NOT NULL, category TEXT,
  unit_cost NUMERIC(12,4), unit_price NUMERIC(12,4), pack_size INTEGER NOT NULL DEFAULT 1,
  minimum_order_qty INTEGER NOT NULL DEFAULT 1, active BOOLEAN NOT NULL DEFAULT TRUE,
  CHECK (pack_size > 0), CHECK (minimum_order_qty > 0)
);
CREATE TABLE IF NOT EXISTS fact_daily_sales (
  business_date DATE NOT NULL, store_id TEXT NOT NULL REFERENCES dim_store(store_id),
  product_id TEXT NOT NULL REFERENCES dim_product(product_id), units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
  unit_price NUMERIC(12,4), promotion_flag BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (business_date, store_id, product_id)
);
CREATE TABLE IF NOT EXISTS fact_inventory_snapshot (
  snapshot_ts TIMESTAMPTZ NOT NULL, store_id TEXT NOT NULL REFERENCES dim_store(store_id),
  product_id TEXT NOT NULL REFERENCES dim_product(product_id), on_hand INTEGER NOT NULL CHECK (on_hand >= 0),
  on_order INTEGER NOT NULL DEFAULT 0 CHECK (on_order >= 0),
  available_to_promise INTEGER, stockout_flag BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (snapshot_ts, store_id, product_id)
);
CREATE TABLE IF NOT EXISTS fact_purchase_order_line (
  po_line_id BIGSERIAL PRIMARY KEY, po_number TEXT NOT NULL, store_id TEXT NOT NULL REFERENCES dim_store(store_id),
  product_id TEXT NOT NULL REFERENCES dim_product(product_id), ordered_qty INTEGER NOT NULL CHECK (ordered_qty > 0),
  order_date DATE NOT NULL, expected_receipt_date DATE, received_qty INTEGER NOT NULL DEFAULT 0,
  supplier_id TEXT, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fact_promotion (
  promotion_id TEXT NOT NULL, store_id TEXT REFERENCES dim_store(store_id), product_id TEXT REFERENCES dim_product(product_id),
  start_date DATE NOT NULL, end_date DATE NOT NULL, discount_pct NUMERIC(5,2), campaign_type TEXT,
  PRIMARY KEY (promotion_id, store_id, product_id), CHECK (end_date >= start_date)
);
CREATE TABLE IF NOT EXISTS forecast_run (
  run_id UUID PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), model_name TEXT NOT NULL,
  model_version TEXT NOT NULL, horizon_days INTEGER NOT NULL, data_cutoff DATE NOT NULL,
  evaluation_wape NUMERIC(8,4), status TEXT NOT NULL, metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE IF NOT EXISTS fact_forecast (
  run_id UUID NOT NULL REFERENCES forecast_run(run_id), forecast_date DATE NOT NULL,
  store_id TEXT NOT NULL REFERENCES dim_store(store_id), product_id TEXT NOT NULL REFERENCES dim_product(product_id),
  forecast_units NUMERIC(14,4) NOT NULL CHECK (forecast_units >= 0), lower_bound NUMERIC(14,4), upper_bound NUMERIC(14,4),
  PRIMARY KEY (run_id, forecast_date, store_id, product_id)
);
CREATE TABLE IF NOT EXISTS model_monitoring_daily (
  metric_date DATE NOT NULL, model_name TEXT NOT NULL, store_id TEXT, product_id TEXT,
  wape NUMERIC(10,4), bias_pct NUMERIC(10,4), interval_coverage NUMERIC(8,4), drift_score NUMERIC(10,4),
  sample_count INTEGER NOT NULL, alert_status TEXT NOT NULL DEFAULT 'normal',
  PRIMARY KEY (metric_date, model_name, store_id, product_id)
);
CREATE INDEX IF NOT EXISTS ix_sales_store_product_date ON fact_daily_sales(store_id, product_id, business_date DESC);
CREATE INDEX IF NOT EXISTS ix_inventory_store_product_time ON fact_inventory_snapshot(store_id, product_id, snapshot_ts DESC);
CREATE INDEX IF NOT EXISTS ix_forecast_lookup ON fact_forecast(store_id, product_id, forecast_date);
