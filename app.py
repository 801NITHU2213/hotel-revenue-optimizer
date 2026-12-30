import os
import shutil
import subprocess
import sys
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

CAPACITY = int(open("data/capacity.txt").read()) if os.path.exists("data/capacity.txt") else 225
st.set_page_config(page_title="Hotel Revenue Optimizer", page_icon="🏨", layout="wide")

DATA, BACKUP = "data/hotel_bookings.csv", "data/hotel_bookings_original.csv"
if not os.path.exists(BACKUP):
    shutil.copy(DATA, BACKUP)


def run_pipeline(scripts=("prepare", "pricing")):
    for script in scripts:
        run = subprocess.run([sys.executable, f"pipeline/{script}.py"],
                             capture_output=True, text=True)
        if run.returncode != 0:
            return run.stderr[-800:]


with st.sidebar:
    st.header("Controls")
    e = st.slider("Price sensitivity (assumed)", 0.0, 2.0, 1.0, 0.1,
                  help="How strongly guests react to price changes. Higher means more react.")
    file = st.file_uploader("Upload booking history (CSV)", type="csv")
    st.caption("Use the 'Hotel booking demand' column format, with City Hotel rows.")
    if file and st.button("Run forecast and pricing", type="primary"):
        need = {"hotel", "is_canceled", "arrival_date_year", "arrival_date_month",
                "arrival_date_day_of_month", "stays_in_weekend_nights",
                "stays_in_week_nights", "adr", "reserved_room_type"}
        missing = need - set(pd.read_csv(file, nrows=5).columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            with open(DATA, "wb") as f:
                f.write(file.getvalue())
            with st.spinner("Running the pipeline..."):
                error = run_pipeline()
            if error:
                shutil.copy(BACKUP, DATA)
                run_pipeline()
                st.error(f"That file didn't work, so the original data is back.\n\n{error}")
            else:
                st.success("Updated.")
    if st.button("Restore original data"):
        shutil.copy(BACKUP, DATA)
        with st.spinner("Restoring..."):
            error = run_pipeline()
        if error:
            st.error(error)
        else:
            st.success("Original data restored.")

daily = pd.read_csv("data/daily.csv", parse_dates=["date"])
rec = pd.read_csv("data/recommendations.csv", parse_dates=["date"])
static = daily.adr.tail(28).mean()
peak = int(daily.rooms_sold.max())
CAPACITY = max(CAPACITY, peak)

with st.sidebar:
    total = st.number_input("Total rooms in the hotel", min_value=peak, value=CAPACITY, step=1)
    if st.button("Apply room count"):
        with open("data/capacity.txt", "w") as f:
            f.write(str(total))
        error = run_pipeline(("pricing",))
        if error:
            st.error(error)
            st.stop()
        st.rerun()


def impact(prices, demand, sensitivity):
    rooms = np.minimum(demand * (prices / static) ** -sensitivity, CAPACITY)
    revenue = (prices * rooms).sum()
    return revenue / (CAPACITY * len(prices)), rooms.mean() / CAPACITY, revenue


st.title("🏨 Hotel Revenue Optimizer")
st.caption(f"City hotel · historical data to {daily.date.max():%d %B %Y} · "
           "capacity and price sensitivity are assumed · revenue impact is simulated")
top = st.container()

# make the tabs look like clickable buttons
st.markdown("""
<style>
[role="tablist"] { gap: 10px; flex-wrap: wrap; }
[role="tab"] {
    background: white; border: 2px solid #0f766e; border-radius: 10px;
    padding: 8px 20px; height: auto; cursor: pointer;
}
[role="tab"] p { font-size: 1.05rem; font-weight: 600; color: #14213d; }
[role="tab"]:hover { background: #ccfbf1; }
[role="tab"][aria-selected="true"] { background: #0f766e; }
[role="tab"][aria-selected="true"] p { color: white; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
</style>
""", unsafe_allow_html=True)

st.markdown("**👇 Click a section to explore**")
overview, pricing, business, rooms_tab = st.tabs(
    ["📈 Demand forecast", "💶 Pricing and approval", "📊 Business impact", "🛏️ Rooms and seasons"])

with overview:
    st.subheader("Last 90 days and next 30")
    chart = pd.concat([
        daily.tail(90)[["date", "rooms_sold"]].rename(columns={"rooms_sold": "rooms"}).assign(Series="Actual"),
        rec[["date", "forecast_rooms"]].rename(columns={"forecast_rooms": "rooms"}).assign(Series="Forecast")])
    st.altair_chart(alt.Chart(chart).mark_line(strokeWidth=2.5).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("rooms:Q", title="Rooms booked", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#1f4e79", "#f28e2b"])),
        tooltip=["date:T", "rooms:Q", "Series:N"]), width="stretch")
    st.info("Tested on 180 days of the original data: LightGBM missed by 9.1 rooms a day, "
            "a same-weekday average by 11.2.")

with pricing:
    st.subheader("Recommended prices")
    st.caption("Edit a final price, tick Approve, add a note if you changed it, then save. "
               "Events are real listings with an assumed effect; competitor prices are samples.")
    table = rec[["date", "forecast_rooms", "price", "reason"]].copy()
    table["date"] = table.date.dt.date
    table.insert(2, "rooms_left", CAPACITY - table.forecast_rooms)
    table["final_price"] = table.price
    table["approve"] = False
    table["override_note"] = ""
    edited = st.data_editor(
        table, hide_index=True, width="stretch", height=460,
        disabled=["date", "forecast_rooms", "rooms_left", "price", "reason"],
        column_order=["date", "forecast_rooms", "rooms_left", "price", "final_price",
                      "approve", "override_note", "reason"],
        column_config={
            "date": st.column_config.DateColumn("Date", format="ddd DD MMM"),
            "forecast_rooms": "Forecast",
            "rooms_left": "Rooms left",
            "price": st.column_config.NumberColumn("Suggested", format="€%.2f"),
            "final_price": st.column_config.NumberColumn(
                "Final price", format="€%.2f", required=True,
                min_value=round(static * 0.85, 2), max_value=round(static * 1.15, 2)),
            "approve": "Approve",
            "override_note": "Note",
            "reason": st.column_config.TextColumn("Why this price (EUR)", width="large")})

    if st.button("Save approved prices", type="primary"):
        log = edited[edited.approve].drop(columns="approve")
        changed = (log.final_price - log.price).abs() > 0.005
        if log.empty:
            st.warning("Tick at least one date first.")
        elif (changed & (log.override_note.fillna("") == "")).any():
            st.error("Add a note for every price you changed.")
        else:
            log = log.assign(saved_at=pd.Timestamp.now(), model="lightgbm-v1")
            path = "data/audit_log.csv"
            log.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            st.success(f"Saved {len(log)} price(s) to the audit log.")
    if os.path.exists("data/audit_log.csv"):
        with st.expander("Audit log"):
            st.dataframe(pd.read_csv("data/audit_log.csv"), hide_index=True)

revpar, occ, revenue = impact(edited.final_price, edited.forecast_rooms, e)
old_revpar = (static * edited.forecast_rooms).sum() / (CAPACITY * len(edited))
old_occ = edited.forecast_rooms.mean() / CAPACITY

with top:
    a, b, c, d = st.columns(4)
    a.metric("RevPAR", f"€{revpar:.2f}", f"{revpar / old_revpar - 1:+.1%}", border=True)
    b.metric("Occupancy", f"{occ:.0%}", f"{(occ - old_occ) * 100:+.1f} pts", border=True)
    c.metric("30-day revenue", f"€{revenue:,.0f}", border=True)
    d.metric("Baseline price (28-day avg)", f"€{static:.2f}", border=True)

with business:
    st.subheader("Static vs dynamic pricing (simulated)")
    results = {}
    for name, prices in [("Static", pd.Series(static, index=edited.index)),
                         ("Dynamic", edited.final_price)]:
        rp, oc, rev = impact(prices, edited.forecast_rooms, e)
        results[name] = [f"€{rev / (oc * CAPACITY * len(edited)):.2f}", f"{oc:.0%}",
                         f"€{rev:,.0f}", f"€{rp:.2f}"]
    st.table(pd.DataFrame(results, index=["Average rate", "Occupancy", "Revenue", "RevPAR"]))

    st.subheader("What if guests react differently?")
    rows = []
    for name, s in [("Low", 0.5), ("Medium", 1.0), ("High", 1.5)]:
        r, o, _ = impact(edited.final_price, edited.forecast_rooms, s)
        rows.append({"Price sensitivity": name, "RevPAR (EUR)": round(r, 2),
                     "RevPAR change": f"{r / old_revpar - 1:+.1%}", "Occupancy": f"{o:.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Low-season scenario (hypothetical demand)")
    factor = st.slider("Demand compared with the forecast", 0.50, 1.00, 0.65, 0.05)
    low = rec.forecast_rooms * factor
    low_price = static * (1 + np.clip(low / CAPACITY - 0.85, -0.15, 0.15))
    new_r, new_o, _ = impact(low_price, low, e)
    old_r, old_o, _ = impact(pd.Series(static, index=low.index), low, e)
    x, y = st.columns(2)
    x.metric("RevPAR", f"€{new_r:.2f}", f"{new_r / old_r - 1:+.1%}", border=True)
    y.metric("Occupancy", f"{new_o:.0%}", f"{(new_o - old_o) * 100:+.1f} pts", border=True)
    st.caption("Demand-based pricing only, without events or competitor rates.")


@st.cache_data
def room_mix(modified, last_day):
    df = pd.read_csv("data/hotel_bookings.csv")
    df = df[(df.hotel == "City Hotel") & (df.is_canceled == 0) & (df.adr > 0)].copy()
    df["arrival"] = pd.to_datetime(
        df.arrival_date_year.astype(str) + "-" + df.arrival_date_month + "-"
        + df.arrival_date_day_of_month.astype(str), format="%Y-%B-%d")
    df["nights"] = df.stays_in_weekend_nights + df.stays_in_week_nights
    df = df[df.nights > 0]
    df["date"] = [list(pd.date_range(a, periods=n)) for a, n in zip(df.arrival, df.nights)]
    x = df.explode("date")
    x = x[(x.date > last_day - pd.Timedelta(days=90)) & (x.date <= last_day)]
    return x.groupby("reserved_room_type").agg(sold=("adr", "size"), adr=("adr", "mean"))


with rooms_tab:
    st.subheader("Room inventory by type")
    mix = room_mix(os.path.getmtime("data/hotel_bookings.csv"), daily.date.max())
    share = mix.sold / mix.sold.sum()
    ratio = mix.adr / (mix.adr * share).sum()
    day = st.selectbox("Date", list(rec.date.dt.date))
    row = rec[rec.date.dt.date == day].iloc[0]
    types = pd.DataFrame({
        "Room type": mix.index,
        "Rooms (assumed)": (share * CAPACITY).round().astype(int).values,
        "Expected booked": (share * row.forecast_rooms).round().astype(int).values,
        "Suggested price (EUR)": (row.price * ratio).round(2).values})
    types.insert(3, "Rooms left", types["Rooms (assumed)"] - types["Expected booked"])
    st.dataframe(types[types["Rooms (assumed)"] > 0], hide_index=True, width="stretch")
    st.caption("Estimated from each type's share of the last 90 days of bookings.")

    st.subheader("Seasonality: average by month")
    month = daily.groupby(daily.date.dt.month)[["rooms_sold", "adr"]].mean()
    month["Occupancy %"] = month.rooms_sold / CAPACITY * 100
    month["Month"] = [pd.Timestamp(2000, m, 1).strftime("%b") for m in month.index]
    left, right = st.columns(2)
    for col, field, title in [(left, "Occupancy %", "Occupancy (%)"),
                              (right, "adr", "Average daily rate (EUR)")]:
        col.altair_chart(alt.Chart(month).mark_bar(color="#1f4e79").encode(
            x=alt.X("Month:N", sort=list(month.Month), title=None),
            y=alt.Y(f"{field}:Q", title=title)), width="stretch")


with business:
    st.subheader("How we would prove it in a real hotel")
    st.write("Charge different prices on similar weekdays, chosen at random, "
             "then compare RevPAR and occupancy.")
    groups = {"Usual price": 1.00, "5% higher": 1.05, "5% lower": 0.95}
    rng = np.random.default_rng(42)
    plan = pd.DataFrame({"Date": rec.date.dt.date, "Day": rec.date.dt.day_name(), "Group": ""})
    for day_name in plan.Day.unique():
        rows = plan.Day == day_name
        plan.loc[rows, "Group"] = rng.permutation(
            np.resize(rng.permutation(list(groups)), rows.sum()))
    plan["Test price (EUR)"] = (static * plan.Group.map(groups)).round(2)
    st.dataframe(plan, hide_index=True, width="stretch")
    st.caption("A proposed plan, not a result. 30 days is only a first batch; "
               "a reliable answer would likely take several months.")