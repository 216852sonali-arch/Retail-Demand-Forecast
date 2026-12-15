# import pandas as pd
from retail_forecast.panel.data import FEATURES, add_panel_features, generate_demo_panel
# from retail_forecast.panel.model import PanelForecaster


def test_demo_panel_has_multiple_stores_products_and_stockout_labels(tmp_path):
    path = tmp_path / "panel.csv"
    df = generate_demo_panel(path, days=45, seed=7)
    assert df.store_id.nunique() == 8
    assert df.product_id.nunique() == 12
    assert {"units_sold", "inventory_on_hand", "stockout_flag", "true_demand_demo_only"}.issubset(df.columns)
    assert (df.units_sold <= df.true_demand_demo_only).all()
    assert (df.loc[df.stockout_flag == 1, "true_demand_demo_only"] > df.loc[df.stockout_flag == 1, "units_sold"]).all()


def test_panel_features_are_lagged_and_available_after_warmup(tmp_path):
    path = tmp_path / "panel.csv"
    df = generate_demo_panel(path, days=45, seed=7)
    featured = add_panel_features(df)
    assert set(FEATURES).issubset(featured.columns)
    assert featured.dropna(subset=FEATURES).shape[0] > 0
