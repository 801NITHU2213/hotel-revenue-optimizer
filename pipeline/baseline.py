import pandas as pd

d = pd.read_csv("data/daily.csv", parse_dates=["date"], index_col="date").asfreq("D")

errors, actuals = [], []

# test on the last six 30-day periods
for i in range(6, 0, -1):
    start = len(d) - 30 * i
    history = d.rooms_sold.iloc[:start]        # only the past
    test = d.rooms_sold.iloc[start:start + 30]

    # average of the last 4 same weekdays
    avg = history.groupby(history.index.dayofweek).apply(lambda s: s.tail(4).mean())
    pred = pd.Series(test.index.dayofweek.map(avg), index=test.index)

    errors.append((test - pred).abs())
    actuals.append(test)

errors, actuals = pd.concat(errors), pd.concat(actuals)
print(f"MAE:  {errors.mean():.1f} rooms")
print(f"WAPE: {errors.sum() / actuals.sum():.1%}")