import pandas as pd
import pytest
from retail_forecast.panel.inventory import recommend_inventory


def test_inventory_recommendation_respects_moq_and_pack_size():
    fc = pd.DataFrame({"forecast_units": [10, 12, 11, 13, 12]})
    result = recommend_inventory(fc, on_hand=2, on_order=0, lead_time_days=2,
                                 review_period_days=1, moq=6, pack_size=3)
    assert result["recommended_order_qty"] >= 6
    assert result["recommended_order_qty"] % 3 == 0
    assert result["stockout_risk"] is True


def test_inventory_rejects_insufficient_forecast_horizon():
    with pytest.raises(ValueError):
        recommend_inventory(pd.DataFrame({"forecast_units": [10, 12]}), 2, 0, 3)
