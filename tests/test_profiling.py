import pandas as pd
from retail_forecast.profiling.report import profile


def test_profile_reports_quality_and_exports(tmp_path):
    source = tmp_path / 'panel.csv'
    frame = pd.DataFrame({
        'date': pd.date_range('2025-01-01', periods=4).repeat(1),
        'store_id': ['S1'] * 4,
        'product_id': ['P1'] * 4,
        'units_sold': [2, 3, 4, 5],
        'inventory_on_hand': [10, 8, 5, 2],
        'stockout_flag': [0, 0, 0, 1],
        'true_demand_demo_only': [2, 3, 4, 7],
        'estimated_lost_sales_demo_only': [0, 0, 0, 2],
    })
    frame.to_csv(source, index=False)
    out = tmp_path / 'report'
    result = profile(source, out)
    assert result['dataset']['rows'] == 4
    assert result['duplicate_business_keys'] == 0
    assert result['stockout_analysis']['stockout_rows'] == 1
    assert (out / 'dataset_quality_report.md').exists()
    assert (out / 'dataset_quality_report.json').exists()
    assert (out / 'store_sales_distribution.csv').exists()
    assert (out / 'sku_sales_distribution.csv').exists()
