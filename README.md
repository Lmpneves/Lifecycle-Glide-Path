# Lifecycle Glide Path: backtest explorer

A Streamlit app around the investment strategy in `FM_notebook.ipynb` (2270 Financial Modeling group
assignment, Nova SBE). The strategy holds 100% equity for its first years, then moves part of the portfolio
into short-term US Treasuries every January until it reaches its final equity weight in the target year.
The app lets the user change the two glide-path settings (final equity weight and years at 100% equity)
and compares the result with the product's own settings, a 60/40 portfolio and world equity, from
January 1997 to December 2025.

- **Live app:** https://lifecycle-glide-path.streamlit.app
- **Notebook:** `FM_notebook.ipynb` in this repository (the source of every calculation)

## What the app shows
- Growth of $1 for each portfolio, net of costs (log scale)
- Performance measures: average return, volatility, Sharpe ratio, alpha, beta, information ratio, CAGR,
  maximum drawdown (alpha, beta and information ratio against the 60/40)
- The strategy's weights held each month
- A saver investing $500 a month: final pot, money-weighted return (IRR), worst 12-month loss

## Data
Downloaded live when the app starts (no data files): monthly prices of Vanguard funds from Yahoo
Finance through `yfinance` (VTSMX, VGTSX, VFISX, VBMFX), and the 3-month T-bill rate (TB3MS) from FRED.

## Run it locally
Requires Python 3.12 and an internet connection.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser at http://localhost:8501.

## Consistency with the notebook
The calculation functions in `app.py` are copied from the notebook. Two of them, `target_equity` and
`strategy_rule`, also take the glide settings as arguments, so the app can run two settings side by side;
with the product's settings (10 years, 40%) they give exactly the notebook's results. This was checked by
running both on the same data: every monthly return, weight and value, the measures table and the saver
results are identical.

## AI use
Claude Code (Anthropic) assisted with the Python coding and the development of this app. The group
reviewed the code section by section and checked the app's results against the notebook as described above.
