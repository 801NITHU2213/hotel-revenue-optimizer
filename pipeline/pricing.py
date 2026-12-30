import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import lightgbm as lgb

d = pd.read_csv("data/daily.csv", parse_dates=["date"], index_col="date").asfreq("D")
n = len(d)
CAPACITY = int(open("data/capacity.txt").read()) if os.path.exists("data/capacity.txt") else 225
CAPACITY = max(CAPACITY, int(d.rooms_sold.max()))   # never below the busiest night
future = pd.date_range(d.index[-1] + pd.Timedelta(days=1), periods=30)
y = pd.concat([d.rooms_sold, pd.Series(np.nan, index=future)])


def make_rows(origin):
    past = y.iloc[:origin]
    rows = []
    for h, date in enumerate(y.index[origin:origin + 30], 1):
        rows.append({
            "days_ahead": h, "weekday": date.day_of_week, "month": date.month,
            "base": past[past.index.day_of_week == date.day_of_week].tail(4).mean(),
            "last7": past.tail(7).mean(), "last28": past.tail(28).mean(),
            "last_year": y.get(date - pd.Timedelta(days=364), np.nan),
            "actual": y[date]})
    return pd.DataFrame(rows)


# forecast the next 30 days
train = pd.concat([make_rows(o) for o in range(28, n - 29)])
test = make_rows(n)
model = lgb.LGBMRegressor(objective="mae", n_estimators=300, learning_rate=0.02,
                          num_leaves=15, min_child_samples=50, verbose=-1)
model.fit(train.drop(columns="actual"), train.actual - train.base)
forecast = (test.base + model.predict(test.drop(columns="actual"))).clip(0, CAPACITY)

# events and competitor prices (competitor values are samples)
if os.path.exists("data/market.csv"):
    market = pd.read_csv("data/market.csv", parse_dates=["date"], index_col="date")
else:
    market = pd.DataFrame(columns=["event", "competitor_price"])

# recommend prices
static = d.adr.tail(28).mean()
previous, out = static, []

for date, demand in zip(future, forecast):
    occ = demand / CAPACITY
    event, comp = "", np.nan
    if date in market.index:
        if pd.notna(market.at[date, "event"]):
            event = market.at[date, "event"]
        comp = market.at[date, "competitor_price"]

    demand_adj = static * np.clip(occ - 0.85, -0.15, 0.15)
    event_adj = static * 0.05 if event else 0
    comp_adj = 0 if pd.isna(comp) else np.clip(0.2 * (comp - static), -0.05 * static, 0.05 * static)

    wanted = static + demand_adj + event_adj + comp_adj
    price = np.clip(wanted, static * 0.85, static * 1.15)
    price = np.clip(price, previous * 0.90, previous * 1.10)
    previous = price

    reason = f"Demand {occ:.0%}: {demand_adj:+.0f}"
    if event:
        reason += f" | {event}: {event_adj:+.0f}"
    if pd.notna(comp):
        reason += f" | Competitor {comp:.0f}: {comp_adj:+.0f}"
    if abs(price - wanted) > 0.5:
        reason += f" | Price limit: {price - wanted:+.0f}"

    out.append({"date": date.date(), "forecast_rooms": round(demand),
                "price": round(price, 2), "reason": reason})

result = pd.DataFrame(out)
result.to_csv("data/recommendations.csv", index=False)
print(result.to_string(index=False))

# test the prices under three assumed price sensitivities
print(f"\nStatic price: {static:.2f} EUR")
old_revpar = (static * forecast).sum() / (CAPACITY * 30)
old_occ = forecast.mean() / CAPACITY

for name, e in [("Low", 0.5), ("Medium", 1.0), ("High", 1.5)]:
    rooms = np.minimum(forecast.values * (result.price / static) ** -e, CAPACITY)
    revpar = (result.price * rooms).sum() / (CAPACITY * 30)
    print(f"{name} sensitivity: RevPAR {old_revpar:.2f} -> {revpar:.2f} "
          f"({revpar / old_revpar - 1:+.1%}), occupancy {old_occ:.0%} -> {rooms.mean() / CAPACITY:.0%}")