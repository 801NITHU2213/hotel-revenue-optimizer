# Hotel Revenue Optimizer

Forecasts 30 days of hotel demand, recommends explainable room prices,
and records manager approvals.

## Run
1. Download "Hotel booking demand" from Kaggle and save it as data/hotel_bookings.csv
2. Then run:

        pip install -r requirements.txt
        python pipeline/prepare.py
        python pipeline/pricing.py
        streamlit run app.py

## Results
Forecast error (MAE) over 180 test days: 9.1 rooms, against 11.2 for a
same-weekday average.

## Assumptions and limitations
- Capacity of 225 rooms is assumed.
- Events are real listings with an assumed price effect.
- Competitor prices are sample values.
- Pricing uses transparent rules; machine learning forecasts demand only.
- Price sensitivity is assumed, so revenue impact is simulated:
  +6.0% (low), 0% (medium), -5.7% (high).
- Data ends August 2017.

## Next steps
Run price tests in a real hotel, connect live competitor and event feeds,
and monitor forecast error.