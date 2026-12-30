import pandas as pd

df = pd.read_csv("data/hotel_bookings.csv")
df = df[(df.hotel == "City Hotel") & (df.is_canceled == 0)].copy()

df["arrival"] = pd.to_datetime(
    df.arrival_date_year.astype(str) + "-" + df.arrival_date_month + "-"
    + df.arrival_date_day_of_month.astype(str), format="%Y-%B-%d")
df["nights"] = df.stays_in_weekend_nights + df.stays_in_week_nights
df = df[(df.nights > 0) & (df.adr > 0)]

# one row per occupied room per night
df["date"] = [list(pd.date_range(a, periods=n))
              for a, n in zip(df.arrival, df.nights)]
nights = df.explode("date")
nights["date"] = pd.to_datetime(nights["date"])

daily = nights.groupby("date").agg(
    rooms_sold=("adr", "size"), adr=("adr", "mean"), revenue=("adr", "sum"))

# drop the edges, where stays are only partly recorded
daily = daily.loc[df.arrival.min() + pd.Timedelta(days=14):df.arrival.max()]

daily.to_csv("data/daily.csv")
print(daily.describe())