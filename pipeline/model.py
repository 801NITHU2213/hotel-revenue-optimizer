import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import lightgbm as lgb

y = pd.read_csv("data/daily.csv", parse_dates=["date"], index_col="date").rooms_sold.asfreq("D")
CAPACITY = 225   # assumed

def make_rows(origin):
    """Features for the 30 days from origin, using only earlier data."""
    past = y.iloc[:origin]
    rows = []
    for h, date in enumerate(y.index[origin:origin + 30], 1):
        rows.append({
            "days_ahead": h, "weekday": date.dayofweek, "month": date.month,
            "base": past[past.index.dayofweek == date.dayofweek].tail(4).mean(),
            "last7": past.tail(7).mean(), "last28": past.tail(28).mean(),
            "last_year": y.get(date - pd.Timedelta(days=364), float("nan")),
            "actual": y[date]})
    return pd.DataFrame(rows)

rows = {o: make_rows(o) for o in range(28, len(y) - 29)}
errors, actuals = [], []

for i in range(6, 0, -1):
    start = len(y) - 30 * i
    train = pd.concat([rows[o] for o in range(28, start - 29)])
    test = rows[start]

    model = lgb.LGBMRegressor(objective="mae", n_estimators=300, learning_rate=0.02,
                              num_leaves=15, min_child_samples=50, verbose=-1)
    model.fit(train.drop(columns="actual"), train.actual - train.base)

    pred = (test.base + model.predict(test.drop(columns="actual"))).clip(0, CAPACITY)
    errors.append((test.actual - pred).abs())
    actuals.append(test.actual)

errors, actuals = pd.concat(errors), pd.concat(actuals)
print(f"MAE:  {errors.mean():.1f} rooms")
print(f"WAPE: {errors.sum() / actuals.sum():.1%}")