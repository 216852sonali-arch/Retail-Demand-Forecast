from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/industrial_demo/store_sku_daily.csv"
out = ROOT / "data/marts/industrial"
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(source, parse_dates=["date"])
df[["date"]].drop_duplicates().sort_values("date").assign(year=lambda x:x.date.dt.year, month=lambda x:x.date.dt.month,
    day=lambda x:x.date.dt.day, day_of_week=lambda x:x.date.dt.dayofweek).to_csv(out/"dim_date.csv", index=False)
df[["store_id"]].drop_duplicates().sort_values("store_id").to_csv(out/"dim_store.csv", index=False)
df[["product_id","category","unit_cost","unit_price"]].drop_duplicates().sort_values("product_id").to_csv(out/"dim_product.csv", index=False)
df.drop(columns=["true_demand_demo_only","estimated_lost_sales_demo_only"]).to_csv(out/"fact_store_sku_daily.csv", index=False)
df.groupby(["store_id","product_id"],as_index=False).agg(units_sold=("units_sold","sum"),stockout_rate=("stockout_flag","mean"),
    avg_on_hand=("inventory_on_hand","mean")).to_csv(out/"mart_store_sku_performance.csv", index=False)
print(f"Exported Power BI-ready panel marts to {out}")
