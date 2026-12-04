"""Lifecycle Glide Path: backtest explorer.

Streamlit app around the strategy in FM_notebook.ipynb. The calculation functions are copied from the
notebook; the two that are generalised (target_equity, strategy_rule) are marked where they are defined.
Run locally with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
import yfinance as yf
from scipy.optimize import brentq

# =====================================================================================================
# Parameters (copied from the notebook's parameters cell; only what the app uses)
# =====================================================================================================
START_DATE = "1997-01-01"   # first monthly return: January 1997
END_DATE = "2025-12-31"     # last monthly return: December 2025 (the target date is the end of 2025)

TICKERS = {
    "us": "VTSMX",           # Vanguard Morningstar Total Stock Market Index (US equity)
    "intl": "VGTSX",         # Vanguard Total International Stock Index (international equity)
    "bonds": "VFISX",        # Vanguard Short-Term Treasury (strategy's bonds)
    "bonds_60_40": "VBMFX",  # Vanguard Total Bond Market Index (bonds of the 60/40 benchmark)
}
RF_SERIES = "TB3MS"  # FRED: 3-month T-bill, secondary market, monthly average, % per year

US_SHARE_START = 0.42   # US share of world equity in 1996 (Tesar, Stulz et al. 1999, Table 5.10, IFC data)
YEARS_FULL_EQUITY = 10  # 100% equity for the first 10 calendar years of the sample (the product)
FINAL_EQUITY = 0.40     # equity weight at the last January of the sample (the product)

EQUITY_60_40 = 0.60     # 60% VTSMX / 40% VBMFX, rebalanced every January

COST_RATE = 0.0010  # 10 bps x two-way turnover
MGMT_FEE = 0.0005   # our management fee, 0.05% a year, deducted monthly (fee / 12) from the strategy return;
                    # peer: Vanguard Target Retirement 2060 (VTTSX), 0.08% total fee (Vanguard, VTTSX fund profile page, as of 28 Jan 2026)

MONTHLY_CONTRIBUTION = 500  # USD per month, constant in nominal terms

# Values derived from the parameters above (not assumptions).
start, end = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
DOWNLOAD_START = (start - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
DOWNLOAD_END = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
GLIDE_START_YEAR = start.year + YEARS_FULL_EQUITY
GLIDE_END_YEAR = end.year

# Colours and labels (copied from the notebook's setup cell).
COLOURS = {
    "Strategy": "#0b4f8a",
    "60/40": "#e09f3e",
    "World equity": "#8c8c8c",
}
ASSET_COLOURS = {"us": "#0b4f8a", "intl": "#6fa8dc", "bonds": "#d9c27a"}
FUND_LABELS = {
    "us": "US equity (VTSMX)",
    "intl": "International equity (VGTSX)",
    "bonds": "Short-term Treasuries (VFISX)",
    "bonds_60_40": "Total bond market (VBMFX)",
}

# =====================================================================================================
# Calculation functions (copied from the notebook)
# =====================================================================================================

# ---- Data (notebook chapter 3), exact copies ---------------------------------------------------------
def download_prices(tickers, start, end):
    """Month-end total-return prices from Yahoo Finance, one column per role (e.g. "us")."""
    daily = yf.download(list(tickers.values()), start=start, end=end, auto_adjust=True, progress=False)["Close"]
    # Yahoo returns tickers in alphabetical order: rename to roles and keep the order of the dict.
    daily = daily.rename(columns={ticker: role for role, ticker in tickers.items()})[list(tickers)]
    empty = [tickers[role] for role in tickers if daily[role].isna().all()]
    if empty:
        raise ValueError(f"No data downloaded for {empty}: stopping.")
    # Last close of each month (dividends and splits included through auto_adjust).
    return daily.resample("ME").last()


def download_tbill(series, start, end):
    """Monthly T-bill rate from FRED, % per year, labelled at the month-end."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    rate = pd.read_csv(url, index_col=0, parse_dates=True)[series]
    rate = pd.to_numeric(rate, errors="coerce")  # FRED marks missing values with "."
    # FRED dates a month by its first day. Moving the label to the month-end does not change the value:
    # it is still that month's average rate. The one-month lag is applied separately.
    rate.index = rate.index + pd.offsets.MonthEnd(0)
    return rate.loc[start:end]


# ---- Allocation rule and engine (notebook chapter 4) -------------------------------------------------
# Generalised from the notebook: `final_equity` is an argument (default FINAL_EQUITY), so the app can run
# two glide settings. With the default arguments it is the notebook's function.
def target_equity(year, glide_start=GLIDE_START_YEAR, glide_end=GLIDE_END_YEAR, final_equity=FINAL_EQUITY):
    """Equity weight set in January of `year`: 100% before the glide, then one equal step down each January
    until final_equity is reached in `glide_end`. Depends only on the calendar year."""
    if year < glide_start:
        return 1.0
    step = (1 - final_equity) / (glide_end - glide_start + 1)
    steps = min(year, glide_end) - glide_start + 1
    return 1.0 - step * steps


# Exact copy.
def us_share(drifted, start_share=US_SHARE_START):
    """US share of the equity held; the starting world split (1996 by default) before anything is held."""
    equity = drifted["us"] + drifted["intl"]
    return drifted["us"] / equity if equity > 0 else start_share


# Generalised from the notebook: `glide_start` and `final_equity` are arguments, passed on to
# target_equity. With the default arguments it is the notebook's function.
def strategy_rule(year, drifted, glide_start=GLIDE_START_YEAR, final_equity=FINAL_EQUITY):
    """Equity at the glide target; US and international keep their drifted ratio."""
    equity, share = target_equity(year, glide_start, final_equity=final_equity), us_share(drifted)
    return pd.Series({"us": equity * share, "intl": equity * (1 - share), "bonds": 1 - equity})


# Exact copies from here to the end of the calculation functions.
def rule_60_40(year, drifted):
    """Fixed 60% US equity / 40% total bond market."""
    return pd.Series({"us": EQUITY_60_40, "bonds_60_40": 1 - EQUITY_60_40})


def world_equity_rule(year, drifted):
    """100% equity at the drifted US/international ratio, so it never trades after the first purchase."""
    share = us_share(drifted)
    return pd.Series({"us": share, "intl": 1 - share})


def run_portfolio(fund_returns, rule, cost_rate=COST_RATE, fee=0.0, initial=1.0, contribution=0.0):
    """Month-by-month backtest on dollar holdings.

    fund_returns: monthly simple returns, one column per fund held.
    rule:         January rule, (year, drifted weights) -> target weights.
    At the previous month-end close, new money (`initial` in the first month, `contribution` afterwards)
    comes in and, in January, the holdings are reset to the rule's target. New money in other months buys
    the latest January target. Output per month: net and gross return, turnover, value, the weights
    held (w_<fund>) and the drifted weights before trading (drift_<fund>). Costs are cost_rate x two-way
    turnover, the fee is fee / 12 a month, and both are taken from that month's return.
    """
    funds = list(fund_returns.columns)
    holdings = pd.Series(0.0, index=funds)  # dollars in each fund at the latest close
    rows = []
    for i, (date, r) in enumerate(fund_returns.iterrows()):
        cash = initial if i == 0 else contribution
        value = holdings.sum() + cash
        drifted = holdings / holdings.sum() if holdings.sum() > 0 else holdings  # before trading
        if i == 0 or date.month == 1:
            target = rule(date.year, drifted)[funds]
            new_holdings = target * value
        else:
            new_holdings = holdings + cash * target
        turnover = (new_holdings - holdings).abs().sum() / value  # two-way, as a share of value
        weights = new_holdings / value                            # held during this month
        gross = (weights * r).sum()
        net = gross - cost_rate * turnover - fee / 12
        # Grow each fund, then take costs and fee from all funds in proportion (weights unchanged).
        grown = new_holdings * (1 + r)
        holdings = grown * value * (1 + net) / grown.sum()
        rows.append({"return": net, "gross": gross, "turnover": turnover, "value": holdings.sum(),
                     **{f"w_{fund}": weights[fund] for fund in funds},
                     **{f"drift_{fund}": drifted[fund] for fund in funds}})
    return pd.DataFrame(rows, index=fund_returns.index)


# ---- Performance (notebook chapter 5) ----------------------------------------------------------------
def drawdown(r):
    """Fall from the highest value reached so far, each month (0 at a new high). The peak starts at the
    $1 invested, so a loss in the first month counts."""
    value = (1 + r).cumprod()
    return value / value.cummax().clip(lower=1) - 1


def performance(r, rf, bench=None, period=slice(None)):
    """All measures for one portfolio over one period.

    r, rf, bench: full monthly return series. The drawdown is computed on the full history and then
    restricted to the period, so a phase does not reset the investor's peak.
    """
    dd = drawdown(r).loc[period]
    r, rf = r.loc[period], rf.loc[period]
    excess = r - rf
    underwater = dd < 0
    run_lengths = underwater.groupby((~underwater).cumsum()).sum()  # months in each run below a peak
    out = {
        "Average return": 12 * r.mean(),
        "Volatility": np.sqrt(12) * r.std(),
        "CAGR": (1 + r).prod() ** (12 / len(r)) - 1,
        "Sharpe ratio": 12 * excess.mean() / (np.sqrt(12) * excess.std()),
        "Max drawdown": dd.min(),
        "Max drawdown trough": f"{dd.idxmin():%b %Y}",
        "Longest drawdown (months)": run_lengths.max(),
        # The longest run is unrecovered if it is still running at the period end.
        "Longest drawdown recovered": "no" if underwater.iloc[-1] and run_lengths.iloc[-1] == run_lengths.max()
                                      else "yes",
        "Worst calendar year": ((1 + r).groupby(r.index.year).prod() - 1).min(),
        "Worst 12 months": ((1 + r).rolling(12).apply(np.prod) - 1).min(),
    }
    if bench is not None:
        bench = bench.loc[period]
        fit = sm.OLS(excess, sm.add_constant(bench - rf)).fit()  # excess = alpha + beta x bench excess
        diff = r - bench
        out.update({
            "Alpha": 12 * fit.params.iloc[0],
            "Alpha t-stat": fit.tvalues.iloc[0],
            "Beta": fit.params.iloc[1],
            "Tracking error": np.sqrt(12) * diff.std(),
            "Information ratio": 12 * diff.mean() / (np.sqrt(12) * diff.std()),
        })
    return pd.Series(out)


def format_measures(table):
    """Display copy of a measures table: % to 2 decimals, ratios to 2 decimals,
    months as whole numbers, "-" where a measure does not apply."""
    ratios = ["Sharpe ratio", "Alpha t-stat", "Beta", "Information ratio"]
    text = ["Max drawdown trough", "Longest drawdown recovered"]
    shown = table.astype(object).copy()
    for row in table.index:
        for col in table.columns:
            x = table.loc[row, col]
            if pd.isna(x):
                shown.loc[row, col] = "-"
            elif row in text:
                shown.loc[row, col] = x
            elif row == "Longest drawdown (months)":
                shown.loc[row, col] = f"{x:.0f}"
            elif row in ratios:
                shown.loc[row, col] = f"{x:.2f}"
            else:
                shown.loc[row, col] = f"{x:.2%}"
    return shown


def growth_of_one(r):
    """Value of $1 invested at the close before the first return, starting at exactly 1."""
    start_point = pd.Series(1.0, index=[r.index[0] - pd.offsets.MonthEnd(1)])
    return pd.concat([start_point, (1 + r).cumprod()])


# ---- Monthly saver (notebook chapter 8) --------------------------------------------------------------
def irr(contributions, final_value):
    """Annualised money-weighted return. The monthly rate r at which every contribution,
    grown at r until the end, adds up to the final pot; returned as (1 + r)^12 - 1."""
    months_invested = np.arange(len(contributions), 0, -1)  # the first contribution earns every month
    gap = lambda r: (contributions.values * (1 + r) ** months_invested).sum() - final_value
    return (1 + brentq(gap, -0.99, 1.0)) ** 12 - 1


def twelve_month_losses(pot_value, contributions):
    """Investment gain or loss over each 12 consecutive months, in dollars: the change in the
    pot minus the contributions made in those months. Labelled by the month the window ends."""
    # The pot is 0 at the close before the first contribution, so the first window starts from 0.
    value = pd.concat([pd.Series(0.0, index=[pot_value.index[0] - pd.offsets.MonthEnd(1)]), pot_value])
    added = contributions.reindex(value.index, fill_value=0.0)  # money invested at the close before each month
    return (value - value.shift(12) - added.rolling(12).sum()).dropna()


# =====================================================================================================
# Running the backtest (app code: the same calls as the notebook, cached so a slider move only reruns
# what changed)
# =====================================================================================================
@st.cache_data(show_spinner="Downloading data from Yahoo Finance and FRED...")
def load_data():
    """Monthly fund returns and risk-free returns, as in notebook chapter 3."""
    prices = download_prices(TICKERS, DOWNLOAD_START, DOWNLOAD_END)
    tbill = download_tbill(RF_SERIES, DOWNLOAD_START, DOWNLOAD_END)
    returns = prices.pct_change(fill_method=None).loc[START_DATE:END_DATE]
    rf = (tbill.shift(1) / 100 / 12).loc[START_DATE:END_DATE]
    # Every series must run to the last month requested, without gaps.
    last_month = end + pd.offsets.MonthEnd(0)
    if returns.isna().any().any() or rf.isna().any() or returns.index[-1] != last_month or rf.index[-1] != last_month:
        raise ValueError("Missing months in the downloaded data: stopping.")
    return returns, rf


@st.cache_data(show_spinner="Running the strategy...")
def strategy_runs(final_equity, years_full_equity):
    """The strategy at one glide setting: $1 invested at the start, and the monthly saver."""
    returns, _ = load_data()
    glide_start = start.year + years_full_equity
    rule = lambda year, drifted: strategy_rule(year, drifted, glide_start, final_equity)
    funds = returns[["us", "intl", "bonds"]]
    lump = run_portfolio(funds, rule, fee=MGMT_FEE)
    saver = run_portfolio(funds, rule, fee=MGMT_FEE, initial=MONTHLY_CONTRIBUTION,
                          contribution=MONTHLY_CONTRIBUTION)
    return lump, saver


@st.cache_data(show_spinner="Running the benchmarks...")
def benchmark_runs():
    """The 60/40 and world equity benchmarks: $1 invested at the start, and the monthly saver."""
    returns, _ = load_data()
    saver_args = {"initial": MONTHLY_CONTRIBUTION, "contribution": MONTHLY_CONTRIBUTION}
    lumps = {"60/40": run_portfolio(returns[["us", "bonds_60_40"]], rule_60_40),
             "World equity": run_portfolio(returns[["us", "intl"]], world_equity_rule)}
    savers = {"60/40": run_portfolio(returns[["us", "bonds_60_40"]], rule_60_40, **saver_args),
              "World equity": run_portfolio(returns[["us", "intl"]], world_equity_rule, **saver_args)}
    return lumps, savers


MEASURES_SHOWN = ["Average return", "Volatility", "Sharpe ratio", "Alpha", "Beta", "Information ratio",
                  "CAGR", "Max drawdown"]


def measures_for(lumps, rf):
    """Full-sample measures of each portfolio; relative measures vs the 60/40 only, as in the notebook."""
    columns = {}
    for name, port in lumps.items():
        bench = None if name == "60/40" else lumps["60/40"]["return"]
        columns[name] = performance(port["return"], rf, bench)
    first = next(name for name in lumps if name != "60/40")
    return pd.DataFrame(columns).reindex(columns[first].index)


def saver_for(savers, contributions):
    """Total contributed, final pot, IRR and the worst 12-month dollar loss over the whole sample."""
    rows = {}
    for name, pot in savers.items():
        final = pot["value"].iloc[-1]
        losses = twelve_month_losses(pot["value"], contributions)
        rows[name] = {"Total contributed": contributions.sum(), "Final pot": final,
                      "IRR": irr(contributions, final), "Worst 12m loss": losses.min(),
                      "Window end": f"{losses.idxmin():%b %Y}"}
    return pd.DataFrame(rows).T


# =====================================================================================================
# Streamlit interface
# =====================================================================================================
st.set_page_config(page_title="Lifecycle Glide Path", layout="wide")

with st.sidebar:
    st.header("Glide path")
    final_equity = st.slider("Final equity weight (%)", min_value=20, max_value=80,
                             value=round(FINAL_EQUITY * 100), step=5) / 100
    years_full_equity = st.slider("Years at 100% equity", min_value=0, max_value=20,
                                  value=YEARS_FULL_EQUITY, step=1)
    glide_start = start.year + years_full_equity
    steps = GLIDE_END_YEAR - glide_start + 1
    st.caption(f"100% equity {start.year}-{glide_start - 1}; glide Jan {glide_start} to Jan "
               f"{GLIDE_END_YEAR}, {steps} steps of {(1 - final_equity) / steps:.2%}."
               if years_full_equity > 0 else
               f"Glide Jan {glide_start} to Jan {GLIDE_END_YEAR}, {steps} steps of "
               f"{(1 - final_equity) / steps:.2%}.")

is_product = final_equity == FINAL_EQUITY and years_full_equity == YEARS_FULL_EQUITY
YOURS = "Strategy" if is_product else "Strategy (your settings)"
PRODUCT = f"Strategy (product: {YEARS_FULL_EQUITY} years, {FINAL_EQUITY:.0%})"

st.title("Lifecycle Glide Path: a target-date strategy for US savers")
st.markdown(f"*Backtest explorer, {start:%b %Y}–{end:%b %Y}*")
st.markdown(
    "The strategy holds 100% equity for its first years, then moves part of the portfolio into "
    "short-term US Treasuries every January until it reaches its final equity weight in the target year. "
    f"Inside equity, the US and international split starts at the {start.year - 1} world market-cap weights "
    "and is left to drift. Use the sliders to change how long the portfolio stays fully in equity and where "
    "it ends, and compare the result with the 60/40 and world equity benchmarks. The product itself is "
    f"fixed at {YEARS_FULL_EQUITY} years at 100% equity and {FINAL_EQUITY:.0%} equity at the target date. "
    "The sliders show a what-if, not a recommendation."
)

try:
    returns, rf = load_data()
except Exception as error:
    st.error(f"The data could not be downloaded ({error}). Please reload the page in a minute.")
    st.stop()

lump, saver = strategy_runs(final_equity, years_full_equity)
bench_lumps, bench_savers = benchmark_runs()
lumps = {YOURS: lump}
savers = {YOURS: saver}
if not is_product:
    lumps[PRODUCT], savers[PRODUCT] = strategy_runs(FINAL_EQUITY, YEARS_FULL_EQUITY)
lumps.update(bench_lumps)
savers.update(bench_savers)


def line_style(name):
    """Colour, width and dash of each portfolio's line, in the notebook's colours."""
    if name == YOURS:
        return dict(color=COLOURS["Strategy"], width=3)
    if name == PRODUCT:
        return dict(color=COLOURS["Strategy"], width=2, dash="dash")
    return dict(color=COLOURS[name], width=2)


glide_from = pd.Timestamp(f"{glide_start}-01-01")

# ---- Growth of $1 ------------------------------------------------------------------------------------
st.header("Growth of $1")
fig = go.Figure()
for name, port in lumps.items():
    value = growth_of_one(port["return"])
    fig.add_trace(go.Scatter(x=value.index, y=value, name=name, line=line_style(name),
                             hovertemplate="%{x|%b %Y}: $%{y:.2f}"))
fig.add_vrect(x0=glide_from, x1=value.index[-1], fillcolor=COLOURS["Strategy"], opacity=0.06, line_width=0)
fig.update_yaxes(type="log", tickvals=[1, 2, 3, 5, 10, 20], tickprefix="$",
                 title="Value of $1 invested (log scale)")
fig.update_layout(title="Growth of $1, net of costs (shaded: glide phase of your settings)",
                  hovermode="x unified", legend=dict(x=0.01, y=0.99))
st.plotly_chart(fig, width="stretch")

# ---- Measures ----------------------------------------------------------------------------------------
st.header("Performance measures")
measures = measures_for(lumps, rf)
st.dataframe(format_measures(measures.loc[MEASURES_SHOWN]), width="stretch")
st.caption(f"Full sample, {start:%b %Y}–{end:%b %Y}, monthly returns net of costs (and, for the strategy, "
           "the fee). Alpha, beta and information ratio are measured against the 60/40.")

# ---- Weights -----------------------------------------------------------------------------------------
st.header("Weights held each month")
held = lump[["w_us", "w_intl", "w_bonds"]] * 100
fig = go.Figure()
for fund in ["us", "intl", "bonds"]:
    fig.add_trace(go.Scatter(x=held.index, y=held[f"w_{fund}"], name=FUND_LABELS[fund], stackgroup="one",
                             line=dict(color=ASSET_COLOURS[fund], width=0.5),
                             fillcolor=ASSET_COLOURS[fund], hovertemplate="%{x|%b %Y}: %{y:.1f}%"))
fig.add_vrect(x0=glide_from, x1=held.index[-1], fillcolor=COLOURS["Strategy"], opacity=0.06, line_width=0)
fig.update_yaxes(range=[0, 100], title="Weight (%)")
fig.update_layout(title=f"{YOURS}: weights held each month (shaded: glide phase)", hovermode="x unified")
st.plotly_chart(fig, width="stretch")

# ---- Monthly saver -----------------------------------------------------------------------------------
st.header(f"A saver investing ${MONTHLY_CONTRIBUTION:,} a month")
st.markdown("Contributions at every month-end close; the final pot, the money-weighted return (IRR) and the "
            "worst 12-month loss in dollars.")
contributions = pd.Series(float(MONTHLY_CONTRIBUTION), index=returns.index)  # labelled by the month it earns
saver_table = saver_for(savers, contributions)
shown = saver_table.copy()
for col in saver_table.columns:
    if col == "IRR":
        shown[col] = saver_table[col].map(lambda x: f"{x:.2%}")
    elif col != "Window end":
        shown[col] = saver_table[col].map(lambda x: f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}")
# Fixed width for the row labels: otherwise the column keeps the width of the first, shorter labels
# after a slider move and cuts off "Strategy (your settings)".
st.dataframe(shown, width="stretch", column_config={"_index": st.column_config.Column(width="large")})

fig = go.Figure()
for name, pot in savers.items():
    fig.add_trace(go.Scatter(x=pot.index, y=pot["value"], name=name, line=line_style(name),
                             hovertemplate="%{x|%b %Y}: $%{y:,.0f}"))
fig.add_trace(go.Scatter(x=contributions.index, y=contributions.cumsum(), name="Total contributed",
                         line=dict(color="black", width=1, dash="dot"), hovertemplate="%{x|%b %Y}: $%{y:,.0f}"))
fig.add_vrect(x0=glide_from, x1=contributions.index[-1], fillcolor=COLOURS["Strategy"], opacity=0.06,
              line_width=0)
fig.update_yaxes(tickprefix="$", tickformat=",.0f", title="Value of the pot")
fig.update_layout(title=f"Saver's pot, ${MONTHLY_CONTRIBUTION:,} a month, net of costs (shaded: glide phase)",
                  hovermode="x unified", legend=dict(x=0.01, y=0.99))
st.plotly_chart(fig, width="stretch")

# ---- Assumptions, disclaimer, footer -----------------------------------------------------------------
with st.expander("How this is calculated"):
    st.markdown(
        "Monthly data from Yahoo Finance (Vanguard funds, adjusted for dividends) and FRED (3-month "
        "T-bill, lagged one month). Rebalanced every January, with weights drifting in between. Costs are "
        f"{COST_RATE * 1e4:.0f} bps × two-way turnover, and the strategy also pays a {MGMT_FEE:.2%} yearly fee. "
        "Average return = 12 × mean monthly return; volatility = √12 × standard deviation; the Sharpe ratio "
        "uses excess returns over the T-bill. Alpha (× 12) and beta (not annualized) come from an OLS "
        "regression of excess returns on the 60/40's excess returns, and the information ratio is measured "
        "against the 60/40. The calculation functions are copied from the project notebook; two of them "
        "(the glide target and the strategy rule) also take the glide settings as arguments, and with the "
        "product's settings they give the notebook's results."
    )
st.caption("Past performance does not guarantee future results. The backtest uses funds that still exist "
           "today, and it cannot capture every cost a real investor pays. For education only; not "
           "investment advice.")
REPO_URL = "https://github.com/Lmpneves/Lifecycle-Glide-Path"  # GitHub repository with the source code
st.caption((f"Source code: [GitHub]({REPO_URL})" if REPO_URL else "Source code: to be added")
           + " · Claude Code (Anthropic) assisted with the Python coding and the development of this app.")
