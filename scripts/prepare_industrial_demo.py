from pathlib import Path
from retail_forecast.panel.data import generate_demo_panel
from retail_forecast.panel.model import train_panel_model
from retail_forecast.profiling.report import profile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "industrial_demo" / "store_sku_daily.csv"
MODEL = ROOT / "models" / "panel" / "global_panel_model.joblib"
META = ROOT / "models" / "panel" / "model_metadata.json"

if __name__ == "__main__":
    df = generate_demo_panel(DATA)
    result = train_panel_model(DATA, MODEL, META)
    quality = profile(DATA, ROOT / 'docs' / 'reports')
    print(f"Generated {len(df):,} synthetic store/SKU/day records: {df.store_id.nunique()} stores, {df.product_id.nunique()} SKUs")
    print(f"Trained {result['model_name']} | test WAPE={result['test_wape_pct']:.2f}% | test MAE={result['test_mae']:.2f}")
    print(f"Dataset quality report: {ROOT / 'docs' / 'reports' / 'dataset_quality_report.md'}")
    print("NOTICE: synthetic demo metrics are not real-world business performance.")
