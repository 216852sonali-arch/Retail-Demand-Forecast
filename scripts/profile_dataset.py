from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from retail_forecast.profiling.report import profile  # noqa: E402

if __name__ == '__main__':
    result = profile(ROOT / 'data' / 'industrial_demo' / 'store_sku_daily.csv', ROOT / 'docs' / 'reports')
    print(f"Profiled {result['dataset']['rows']:,} rows; see docs/reports/dataset_quality_report.md")
