# SARIMA Diwali Electronics Demand Forecast

This project forecasts the Diwali-season requirement for three electronics items using a reproducible web dataset and SARIMA time-series models.

## Dataset

The script downloads the public Store Item Demand training data from:

`https://raw.githubusercontent.com/panambY/Store_Item_Demand/master/data/train.csv`

That dataset contains daily `date`, `store`, `item`, and `sales` fields for 50 items across multiple stores. For this electronics scenario, the first three item IDs are treated as:

| Dataset item | Electronics item |
| --- | --- |
| 1 | Smartphones |
| 2 | Laptops |
| 3 | Wireless Earbuds |

Daily demand is aggregated across stores before modeling.

## Model

Each item gets its own SARIMA model:

`SARIMA(1, 1, 1)(1, 1, 1, 7)`

The weekly seasonal period captures day-of-week retail demand cycles. The default forecast target is the 2018 Diwali season because the training data ends on `2017-12-31`; the forecast covers 14 days before and after Diwali 2018.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python sarima_diwali_electronics.py
```

Optional arguments:

```bash
python sarima_diwali_electronics.py --target-year 2018 --diwali-window-days 14
```

## Outputs

The script creates:

| File | Purpose |
| --- | --- |
| `outputs/diwali_electronics_requirements.csv` | Daily forecast and recommended stock by item |
| `outputs/diwali_electronics_summary.csv` | Item-level Diwali window requirement summary |
| `outputs/*_forecast.png` | Forecast charts with the Diwali window highlighted |

`recommended_stock_units` uses the upper 80% forecast interval so the requirement estimate is inventory-oriented rather than just average expected demand.

