"""AI-assisted portfolio risk monitor (Streamlit prototype).

Run:  streamlit run app.py

What it does
1. Pulls adjusted prices from Yahoo Finance (yfinance).
2. Rebuilds the portfolio as actually held, using the Bloomberg PORT weight
   snapshots (including the mid-period switch on 19 Oct 2026).
3. Applies two ML techniques:
   a) Supervised risk-regime classifier (random forest vs logistic regression
      vs persistence baseline, walk-forward validated).
   b) Unsupervised anomaly detection (Isolation Forest) on holdings' returns.
4. Shows classical risk metrics (VaR, CVaR, risk contributions) and a
   reconciliation of the model against Bloomberg's reported daily returns.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Portfolio AI Risk Monitor", layout="wide")

# --------------------------------------------------------------------------
# CONFIG  (edit here if a ticker mapping is wrong)
# --------------------------------------------------------------------------
# name: (Yahoo Finance ticker, quote currency)
# "GBp" = pence sterling -> converted to USD with GBPUSD=X (Bloomberg report is in USD)
ASSETS = {
    "ELI LILLY": ("LLY", "USD"),
    "DELL": ("DELL", "USD"),
    "MICROSOFT": ("MSFT", "USD"),
    "APPLE": ("AAPL", "USD"),
    "S&P 500 ETF": ("VOO", "USD"),            # Bloomberg: VANGUARD S&P 500 ETF
    "FTSE ALL-WORLD": ("VWRA.L", "USD"),      # Bloomberg: VANG FTSE AW USDA
    "NASDAQ-100 (EQQQ)": ("EQQQ.L", "GBp"),   # Bloomberg: INVESCO NASDAQ-100 DIST
    "GOLD ETC": ("SGLN.L", "GBp"),            # Bloomberg: ISHARES PHYSICAL GOLD ETC
}
BENCH = "S&P 500 ETF"

# Bloomberg PORT "% End Wgt" snapshots (portfolio ASTDL), percent
SNAPSHOTS = {
    "2026-10-05": {"ELI LILLY": 10.07, "DELL": 8.10, "MICROSOFT": 7.71,
                   "S&P 500 ETF": 47.04, "FTSE ALL-WORLD": 17.07, "GOLD ETC": 10.02},
    "2026-10-12": {"ELI LILLY": 10.29, "DELL": 8.36, "MICROSOFT": 7.85,
                   "S&P 500 ETF": 46.67, "FTSE ALL-WORLD": 16.86, "GOLD ETC": 9.97},
    # switch happens on 19 Oct: FTSE All-World and gold sold; Apple and EQQQ bought
    "2026-10-19": {"ELI LILLY": 11.02, "DELL": 6.75, "APPLE": 17.02, "MICROSOFT": 7.90,
                   "S&P 500 ETF": 46.96, "NASDAQ-100 (EQQQ)": 10.35},
    "2026-10-26": {"ELI LILLY": 11.33, "DELL": 6.90, "APPLE": 17.01, "MICROSOFT": 7.86,
                   "S&P 500 ETF": 46.74, "NASDAQ-100 (EQQQ)": 10.15},
    "2026-11-02": {"ELI LILLY": 12.71, "DELL": 5.90, "APPLE": 17.01, "MICROSOFT": 7.61,
                   "S&P 500 ETF": 46.70, "NASDAQ-100 (EQQQ)": 10.06},
}
LAST_SNAPSHOT = pd.Timestamp(max(SNAPSHOTS))

# Bloomberg "Tot Rtn 1D" readings (percent) used to validate the reconstruction
BBG_1D = {
    "2026-10-12": {"PORTFOLIO": -0.07, "ELI LILLY": 0.28, "DELL": -1.59, "MICROSOFT": 1.14,
                   "S&P 500 ETF": -0.06, "FTSE ALL-WORLD": 0.11, "GOLD ETC": -0.44},
    "2026-10-19": {"PORTFOLIO": 0.08, "ELI LILLY": -1.33, "DELL": 0.83, "MICROSOFT": 0.84,
                   "S&P 500 ETF": 0.43, "FTSE ALL-WORLD": -0.05, "GOLD ETC": -0.86},
    "2026-10-26": {"PORTFOLIO": 0.52, "ELI LILLY": 0.45, "DELL": 2.33, "APPLE": -1.10,
                   "MICROSOFT": 1.54, "S&P 500 ETF": 0.69, "NASDAQ-100 (EQQQ)": 0.54},
    "2026-11-02": {"PORTFOLIO": -1.25, "ELI LILLY": -0.46, "DELL": -7.43, "APPLE": -1.83,
                   "MICROSOFT": -2.83, "S&P 500 ETF": -0.50, "NASDAQ-100 (EQQQ)": 0.37},
}


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Pulling prices from Yahoo Finance...")
def load_prices(tickers: tuple, start: str) -> pd.DataFrame:
    raw = yf.download(list(tickers), start=start, auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.sort_index()


def build_prices_usd(close: pd.DataFrame) -> pd.DataFrame:
    """Align everything to the US trading calendar and convert pence-sterling lines to USD."""
    cal = close[ASSETS[BENCH][0]].dropna().index
    close = close.reindex(cal).ffill(limit=3)
    out = pd.DataFrame(index=close.index)
    for name, (tkr, ccy) in ASSETS.items():
        s = close[tkr]
        if ccy == "GBp":
            s = s / 100.0 * close["GBPUSD=X"]
        out[name] = s
    return out


# --------------------------------------------------------------------------
# PORTFOLIO RECONSTRUCTION
# --------------------------------------------------------------------------
def build_realised(rets: pd.DataFrame, snapshots: dict):
    """Day-t return = close(t-1) weights x asset returns on t.
    Weights drift with returns between snapshots and reset to the Bloomberg
    weights on each snapshot date. Returns (portfolio returns, contributions, close weights)."""
    snaps = {pd.Timestamp(k): pd.Series(v, dtype=float) for k, v in snapshots.items()}
    dates = sorted(snaps)
    cols = list(rets.columns)

    def norm(s):
        s = s.reindex(cols).fillna(0.0)
        return s / s.sum()

    w = norm(snaps[dates[0]])
    out_ret, out_con, out_w = {}, {}, {}
    for t, rt in rets.loc[rets.index > dates[0]].iterrows():
        rt = rt.fillna(0.0)
        con = w * rt
        out_ret[t], out_con[t] = con.sum(), con
        grown = w * (1 + rt)
        w = grown / grown.sum()
        if t in snaps:
            w = norm(snaps[t])
        out_w[t] = w
    return pd.Series(out_ret), pd.DataFrame(out_con).T, pd.DataFrame(out_w).T


# --------------------------------------------------------------------------
# CLASSICAL RISK
# --------------------------------------------------------------------------
def max_drawdown(r: pd.Series) -> float:
    c = (1 + r).cumprod()
    return float((c / c.cummax() - 1).min())


def risk_table(r: pd.Series, rf: float) -> dict:
    var95, var99 = np.percentile(r, 5), np.percentile(r, 1)
    vol = r.std() * np.sqrt(252)
    return {
        "Annualised return": r.mean() * 252,
        "Annualised volatility": vol,
        "Sharpe ratio": (r.mean() * 252 - rf) / vol if vol > 0 else np.nan,
        "Max drawdown": max_drawdown(r),
        "1-day VaR 95%": var95,
        "1-day VaR 99%": var99,
        "1-day CVaR 95%": r[r <= var95].mean(),
    }


# --------------------------------------------------------------------------
# ML 1: RISK-REGIME CLASSIFIER
# --------------------------------------------------------------------------
def make_features(pr: pd.Series, vix: pd.Series, mkt: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=pr.index)
    f["ret_0"] = pr
    for lag in (1, 2, 3):
        f[f"ret_lag{lag}"] = pr.shift(lag)
    f["vol_5"] = pr.rolling(5).std()
    f["vol_21"] = pr.rolling(21).std()
    f["vol_63"] = pr.rolling(63).std()
    f["vol_ratio_5_63"] = f["vol_5"] / f["vol_63"]
    f["mom_21"] = pr.rolling(21).sum()
    f["downside_dev_21"] = (pr.clip(upper=0) ** 2).rolling(21).mean() ** 0.5
    cum = (1 + pr).cumprod()
    f["drawdown_63"] = cum / cum.rolling(63).max() - 1
    f["vix"] = vix
    f["vix_chg_5"] = vix.pct_change(5)
    f["mkt_ret_5"] = mkt.rolling(5).sum()
    return f


@st.cache_data(show_spinner="Training risk-regime models (walk-forward)...")
def run_regime_model(pr: pd.Series, vix: pd.Series, mkt: pd.Series, H: int, n_splits: int = 5):
    X = make_features(pr, vix, mkt)
    roll = pr.rolling(H).std()                          # realised vol over t-H+1..t (known at t)
    fwd = roll.shift(-H)                                # realised vol over t+1..t+H (the future)
    thr = roll.expanding(min_periods=126).quantile(0.75)  # past-only threshold: no look-ahead
    y = (fwd > thr).astype(float).where(fwd.notna() & thr.notna())

    latest_X = X.dropna().iloc[[-1]]
    data = X.join(y.rename("y")).dropna()
    Xd, yd = data.drop(columns="y"), data["y"]

    rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20,
                                class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))

    oos = pd.DataFrame(index=Xd.index, columns=["rf", "lr", "naive"], dtype=float)
    for tr, te in TimeSeriesSplit(n_splits=n_splits, gap=H).split(Xd):
        if yd.iloc[tr].nunique() < 2:
            continue
        idx = Xd.index[te]
        rf.fit(Xd.iloc[tr], yd.iloc[tr])
        lr.fit(Xd.iloc[tr], yd.iloc[tr])
        oos.loc[idx, "rf"] = rf.predict_proba(Xd.iloc[te])[:, 1]
        oos.loc[idx, "lr"] = lr.predict_proba(Xd.iloc[te])[:, 1]
        oos.loc[idx, "naive"] = Xd.iloc[te]["vol_5"].values      # persistence baseline
    oos = oos.dropna()
    yt = yd.loc[oos.index]

    def auc(s):
        return roc_auc_score(yt, s) if yt.nunique() == 2 else np.nan

    base = max(yt.mean(), 1 - yt.mean())
    metrics = pd.DataFrame({
        "ROC AUC": [auc(oos["rf"]), auc(oos["lr"]), auc(oos["naive"])],
        "Accuracy": [accuracy_score(yt, oos["rf"] > 0.5), accuracy_score(yt, oos["lr"] > 0.5), np.nan],
        "Brier score": [brier_score_loss(yt, oos["rf"]), brier_score_loss(yt, oos["lr"]), np.nan],
    }, index=["Random forest", "Logistic regression", "Persistence (5d vol)"])

    rf.fit(Xd, yd)                                      # final model on all labelled data
    importance = pd.Series(rf.feature_importances_, index=Xd.columns).sort_values()
    return {
        "metrics": metrics, "majority_baseline": base, "base_rate": yt.mean(),
        "n_obs": len(oos), "oos_prob": oos["rf"], "oos_y": yt,
        "current_prob": float(rf.predict_proba(latest_X)[0, 1]),
        "as_of": latest_X.index[0], "importance": importance,
        "model": rf, "latest_X": latest_X, "ranges": Xd.quantile([0.01, 0.99]),
    }


# --------------------------------------------------------------------------
# ML 2: ANOMALY DETECTION
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Fitting Isolation Forest...")
def run_anomaly(rets: pd.DataFrame, holdout: int, contamination: float):
    train = rets.iloc[:-holdout]                         # fit excludes the most recent window
    scaler = StandardScaler().fit(train)
    iso = IsolationForest(n_estimators=300, contamination=contamination,
                          random_state=42).fit(scaler.transform(train))
    Z = scaler.transform(rets)
    score = pd.Series(iso.decision_function(Z), index=rets.index)   # lower = more abnormal
    flag = pd.Series(iso.predict(Z) == -1, index=rets.index)
    z = pd.DataFrame(Z, index=rets.index, columns=rets.columns)
    return score, flag, z


# --------------------------------------------------------------------------
# APP
# --------------------------------------------------------------------------
st.title("Portfolio AI Risk Monitor")
st.caption("Portfolio ASTDL  |  Holdings from Bloomberg PORT, 5 Oct to 2 Nov 2026  |  "
           "Analytical prototype. Not investment advice.")

with st.sidebar:
    st.header("Settings")
    years = st.slider("Price history (years)", 2, 5, 3)
    H = st.slider("Risk forecast horizon (trading days)", 3, 10, 5)
    holdout = st.slider("Anomaly hold-out window (days)", 30, 120, 60)
    contam = st.slider("Anomaly rate (contamination)", 0.005, 0.05, 0.02, step=0.005)
    rf_rate = st.number_input("Risk-free rate (annual)", 0.0, 0.10, 0.04, 0.005)
    extend = st.checkbox("Extend realised path past 2 Nov (assumes no trades)", False)
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()
    with st.expander("Glossary"):
        st.markdown(
            "- **Volatility:** standard deviation of returns. Higher means more risk.\n"
            "- **Drawdown:** decline from a previous peak.\n"
            "- **VaR:** loss threshold. The 95% VaR is exceeded on about 1 day in 20.\n"
            "- **CVaR:** average loss on days beyond the VaR threshold.\n"
            "- **VIX:** implied volatility index for the S&P 500.\n"
            "- **Out-of-sample:** evaluated on data not used in training.\n"
            "- **ROC AUC:** how well a model ranks risky days above calm ones (0.5 = no skill).\n"
            "- **Z-score:** distance from the mean in standard deviations.")

start = (date.today() - timedelta(days=365 * years)).isoformat()
tickers = tuple([t for t, _ in ASSETS.values()] + ["^VIX", "GBPUSD=X"])
try:
    close = load_prices(tickers, start)
except Exception as exc:  # network or Yahoo failure
    st.error(f"Could not download prices: {exc}")
    st.stop()

missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
if missing:
    st.error(f"No data returned for: {missing}. Check the ticker mapping in ASSETS.")
    st.stop()

prices = build_prices_usd(close)
rets = prices.pct_change().iloc[1:]
vix = close["^VIX"].reindex(prices.index).ffill()

real_ret, real_con, real_w = build_realised(rets, SNAPSHOTS)
win = real_ret.index <= (real_ret.index[-1] if extend else LAST_SNAPSHOT)
real_ret_w, real_con_w, real_w_w = real_ret[win], real_con[win], real_w[win]

# Constant-weight back-cast of the CURRENT holdings: long history for ML
cur_w = pd.Series(SNAPSHOTS[max(SNAPSHOTS)]) / 100.0
cur_w = cur_w / cur_w.sum()
cur = list(cur_w.index)
rets_cur = rets[cur].dropna()
proxy = (rets_cur * cur_w[cur]).sum(axis=1)
if len(proxy) < 300:
    st.error("Not enough history for the ML models. Increase the history length.")
    st.stop()
mkt = rets[BENCH].reindex(proxy.index)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Holdings", "Performance", "Risk", "ML: risk regime", "ML: anomalies"])

# ---- Tab 1: holdings
ASSET_TYPE = {"ELI LILLY": "Equities (single names)", "DELL": "Equities (single names)",
              "MICROSOFT": "Equities (single names)", "APPLE": "Equities (single names)",
              "S&P 500 ETF": "Index ETFs", "FTSE ALL-WORLD": "Index ETFs",
              "NASDAQ-100 (EQQQ)": "Index ETFs", "GOLD ETC": "Commodity (gold)"}
with tab1:
    iso_dates = sorted(SNAPSHOTS)
    label = {d: pd.Timestamp(d).strftime("%d %b") for d in iso_dates}
    labels = [label[d] for d in iso_dates]

    with st.expander("Methodology and reading guide", expanded=False):
        st.markdown(
            "Each bar shows portfolio composition on one weekly snapshot date, sourced from Bloomberg PORT "
            "(portfolio ASTDL). Bars sum to 100% and each block is one position's share of the portfolio.\n\n"
            "The dashed line marks the mid-period reallocation. Group positions by holding or by asset type, "
            "and use the table below to compare allocations between any two dates.")

    # identify the reallocation: first snapshot whose set of positions differs from the previous one
    switch = None
    for prev_d, d in zip(iso_dates[:-1], iso_dates[1:]):
        if set(SNAPSHOTS[prev_d]) != set(SNAPSHOTS[d]):
            switch = (prev_d, d)
            break
    if switch:
        prev_d, sw_d = switch
        sold = sorted(set(SNAPSHOTS[prev_d]) - set(SNAPSHOTS[sw_d]))
        bought = sorted(set(SNAPSHOTS[sw_d]) - set(SNAPSHOTS[prev_d]))
        st.info("**Mid-period reallocation (effective " + pd.Timestamp(sw_d).strftime("%d %b %Y") + ")**  \n"
                "Exited: " + ", ".join(f"{n} ({SNAPSHOTS[prev_d][n]:.1f}%)" for n in sold) + "  \n"
                "Initiated: " + ", ".join(f"{n} ({SNAPSHOTS[sw_d][n]:.1f}%)" for n in bought))

    view = st.radio("Group by", ["Individual holding", "Asset type"], horizontal=True)
    key = "Holding" if view == "Individual holding" else "Type"
    rows = [{"Date": label[d], "Holding": n, "Type": ASSET_TYPE[n], "Weight %": w}
            for d, wts in SNAPSHOTS.items() for n, w in wts.items()]
    agg = pd.DataFrame(rows).groupby(["Date", key], sort=False)["Weight %"].sum().reset_index()
    fig = px.bar(agg, x="Date", y="Weight %", color=key, text="Weight %",
                 category_orders={"Date": labels})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="inside")
    fig.update_layout(title="Portfolio composition by snapshot date (% of portfolio)", barmode="stack",
                      yaxis=dict(range=[0, 100], title="Weight (%)"), xaxis_title="")
    if switch:
        fig.add_vline(x=labels.index(label[sw_d]) - 0.5, line_dash="dash", annotation_text="Reallocation")
    st.plotly_chart(fig)

    st.subheader("Allocation change between dates")
    ca, cb = st.columns(2)
    with ca:
        d_from = st.selectbox("From", iso_dates, index=0, format_func=lambda d: label[d])
    with cb:
        d_to = st.selectbox("To", iso_dates, index=len(iso_dates) - 1, format_func=lambda d: label[d])
    names = sorted(set(SNAPSHOTS[d_from]) | set(SNAPSHOTS[d_to]))
    cmp_rows = []
    for n in names:
        a, b = SNAPSHOTS[d_from].get(n, 0.0), SNAPSHOTS[d_to].get(n, 0.0)
        ch = b - a
        status = ("New position" if a == 0 else "Exited" if b == 0 else
                  "Drifted up" if ch > 0.05 else "Drifted down" if ch < -0.05 else "Unchanged")
        cmp_rows.append({"Holding": n, f"{label[d_from]} (%)": a, f"{label[d_to]} (%)": b,
                         "Change (pp)": round(ch, 2), "Movement": status})
    st.dataframe(pd.DataFrame(cmp_rows).set_index("Holding"))
    st.caption("The mid-period reallocation is the only trade. Other changes reflect price drift between "
               "snapshots, which alters each position's weight without any buying or selling.")

    with st.expander("Supplementary: daily weights (drift-adjusted)"):
        w_plot = (real_w_w * 100).loc[:, (real_w_w > 0).any()]
        fig = px.area(w_plot, labels={"value": "Weight (%)", "index": "Date", "variable": "Holding"})
        fig.update_layout(title="Daily close weights used in the performance calculation")
        st.plotly_chart(fig)
        st.write("The performance analytics use these daily weights. They are reset to the reported "
                 "Bloomberg weights on each snapshot date and drift with prices in between.")

# ---- Tab 2: performance
with tab2:
    cum = (1 + real_ret_w).cumprod() - 1
    bench_cum = (1 + rets[BENCH].reindex(real_ret_w.index)).cumprod() - 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio return", f"{cum.iloc[-1] * 100:.2f}%")
    c2.metric(f"Benchmark ({BENCH})", f"{bench_cum.iloc[-1] * 100:.2f}%")
    c3.metric("Excess return", f"{(cum.iloc[-1] - bench_cum.iloc[-1]) * 100:.2f}%")
    st.caption("**Portfolio return:** cumulative return from the 5 Oct close, using the drift-adjusted daily "
               "weights and reflecting the mid-period reallocation. **Benchmark:** the Vanguard S&P 500 ETF "
               "over the same dates. **Excess return:** portfolio minus benchmark, in percentage points.")
    fig = go.Figure()
    fig.add_scatter(x=cum.index, y=cum * 100, name="Portfolio")
    fig.add_scatter(x=bench_cum.index, y=bench_cum * 100, name=BENCH)
    fig.update_layout(title="Cumulative return since 5 Oct close (%)", yaxis_title="%")
    st.plotly_chart(fig)
    st.caption("Both lines start at 0% on the 5 Oct close. A portfolio line above the benchmark means it "
               "outperformed the S&P 500 over that period.")

    contrib = (real_con_w.sum() * 100).sort_values()
    contrib = contrib[contrib != 0]
    fig = px.bar(contrib, orientation="h", labels={"value": "Contribution (pp)", "index": ""})
    fig.update_layout(title="Return contribution by holding (arithmetic, pp)", showlegend=False)
    st.plotly_chart(fig)
    st.caption("Contribution = each day's weight multiplied by that day's return, summed over the period, in "
               "percentage points. The bars add up to the portfolio return. Positions exited in the "
               "reallocation contribute only for the weeks they were held.")

    st.subheader("Data validation: model vs Bloomberg PORT")
    st.write("Portfolio returns are rebuilt from Yahoo Finance prices and the snapshot weights, then validated "
             "against the 1-day total returns reported by Bloomberg PORT. Close agreement confirms the price "
             "data, ticker mapping and holdings, and supports the risk and machine-learning analysis that "
             "follows.")

    rows = []
    for d, vals in BBG_1D.items():
        d = pd.Timestamp(d)
        if d not in real_ret.index or d not in rets.index:
            continue
        for item, bbg in vals.items():
            model = real_ret[d] * 100 if item == "PORTFOLIO" else rets.loc[d, item] * 100
            if pd.isna(model):
                continue
            rows.append({"date": d.date(), "item": item, "Bloomberg %": bbg, "Model %": float(model)})
    rec = pd.DataFrame(rows)

    if rec.empty:
        st.info("None of the Bloomberg reference dates fall inside the downloaded price data.")
    else:
        rec["Gap (bp)"] = (rec["Model %"] - rec["Bloomberg %"]) * 100
        rec["Verdict"] = rec["Gap (bp)"].abs().apply(
            lambda g: "Match" if g <= 15 else "Close" if g <= 50 else "Review")
        c1, c2, c3 = st.columns(3)
        c1.metric("Observations", len(rec))
        c2.metric("Within tolerance (15 bp)", f"{(rec['Gap (bp)'].abs() <= 15).mean() * 100:.0f}%",
                  help="1 basis point (bp) = 0.01%.")
        c3.metric("Median absolute gap", f"{rec['Gap (bp)'].abs().median():.0f} bp")

        st.markdown("**Portfolio level**")
        pf = rec[rec["item"] == "PORTFOLIO"].drop(columns="item").set_index("date")
        st.dataframe(pf.round(2))

        st.markdown("**Position level**")
        pick_d = st.selectbox("Reporting date", sorted(rec["date"].unique()), format_func=lambda d: str(d))
        sel = rec[(rec["date"] == pick_d) & (rec["item"] != "PORTFOLIO")]
        melt = sel.melt(id_vars="item", value_vars=["Bloomberg %", "Model %"],
                        var_name="Source", value_name="1-day return (%)")
        fig = px.bar(melt, x="1-day return (%)", y="item", color="Source", orientation="h",
                     barmode="group")
        fig.update_layout(title=f"1-day return on {pick_d}: Bloomberg vs model", yaxis_title="")
        st.plotly_chart(fig)
        st.dataframe(sel[["item", "Bloomberg %", "Model %", "Gap (bp)", "Verdict"]]
                     .set_index("item").round(2))
        st.caption("Gap = model minus Bloomberg, in basis points. Match: within 15 bp. Close: within 50 bp. "
                   "Review: above 50 bp.")

    with st.expander("Sources of divergence"):
        st.markdown(
            "- **Security mapping.** A Bloomberg security may map to a different listing than the Yahoo ticker used.\n"
            "- **Trading hours.** London-listed funds (EQQQ, gold, FTSE All-World) close before US markets, "
            "so a day's move can fall on a different date.\n"
            "- **Currency.** Bloomberg reports in USD. Sterling-quoted funds are converted at the daily GBPUSD rate.\n"
            "- **Dividends.** Bloomberg reports total return. The model uses adjusted prices, which should be "
            "close but not identical.\n"
            "- **Intra-week trading.** Only weekly snapshots are available, so intra-week trades are not captured.")

# ---- Tab 3: risk
with tab3:
    st.subheader("Current holdings, constant-weight back-cast")
    rt = pd.Series(risk_table(proxy, rf_rate))
    EXPLAIN = {
        "Annualised return": "Mean daily return scaled to one year.",
        "Annualised volatility": "Standard deviation of daily returns scaled to one year.",
        "Sharpe ratio": "Excess return over the risk-free rate per unit of volatility.",
        "Max drawdown": "Largest peak-to-trough decline over the sample.",
        "1-day VaR 95%": "Loss not expected to be exceeded on 95% of days.",
        "1-day VaR 99%": "Loss not expected to be exceeded on 99% of days.",
        "1-day CVaR 95%": "Average loss on the worst 5% of days (expected shortfall).",
    }
    show = pd.DataFrame({
        "Value": [f"{v:.2f}" if k == "Sharpe ratio" else f"{v * 100:.2f}%" for k, v in rt.items()],
        "Interpretation": [EXPLAIN.get(k, "") for k in rt.index]}, index=rt.index)
    st.dataframe(show)
    st.caption("Statistics use daily returns of the current holdings at constant weights over the selected "
               "history. VaR and CVaR are historical (empirical) estimates, not model-based.")

    cov = rets_cur.cov() * 252
    w = cur_w[cov.columns].values
    port_vol = float(np.sqrt(w @ cov.values @ w))
    rc = pd.Series(w * (cov.values @ w) / port_vol, index=cov.columns)
    comp = pd.DataFrame({"Weight %": cur_w[cov.columns] * 100,
                         "Share of risk %": rc / port_vol * 100}).round(1)
    st.subheader("Risk contribution vs weight")
    st.dataframe(comp)
    st.caption("A share of risk well above a position's weight indicates it contributes disproportionately "
               "to portfolio volatility.")
    fig = px.imshow(rets_cur.corr().round(2), text_auto=True, zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", title="Correlation of daily returns")
    st.plotly_chart(fig)
    st.caption("Correlation ranges from -1 to +1. Values near +1 mean two holdings tend to move together, "
               "which limits diversification.")

# ---- Tab 4: risk-regime model
with tab4:
    res = run_regime_model(proxy, vix.reindex(proxy.index).ffill(), mkt, H)
    p_now, base = res["current_prob"], res["base_rate"]
    oos_p, oos_y = res["oos_prob"], res["oos_y"]
    m = res["metrics"]
    auc_rf, auc_lr, auc_nv = m["ROC AUC"].tolist()

    with st.expander("Methodology", expanded=False):
        st.markdown(
            f"**Objective.** Estimate the probability that realised volatility over the next **{H} trading "
            f"days** exceeds the 75th percentile of historical {H}-day volatility (a high-risk regime). "
            f"By construction, roughly 1 window in 4 qualifies.\n\n"
            f"**Model.** Random forest classifier on 13 features: drawdown, momentum, VIX level and change, "
            f"market return, realised-volatility measures and lagged returns. A logistic regression and a "
            f"volatility-persistence baseline serve as benchmarks.\n\n"
            f"**Validation.** Expanding-window walk-forward with an {H}-day gap between training and test "
            f"data. All reported metrics are out-of-sample.")

    # ---- 1. Current reading
    st.subheader("1. Current risk-regime probability")
    ratio = p_now / base if base > 0 else float("nan")
    if ratio < 0.7:
        level, blurb = "Below-normal risk", ("Model inputs indicate subdued conditions. Similar setups preceded "
                                             "high-volatility windows less often than the base rate.")
    elif ratio < 1.4:
        level, blurb = "Normal risk", "Model inputs are close to their historical norm. No clear signal either way."
    else:
        level, blurb = "Elevated risk", ("Model inputs indicate stressed conditions. Similar setups preceded "
                                         "high-volatility windows more often than the base rate.")
    lo_step, hi_step = min(base * 70, 100), min(base * 140, 100)
    g1, g2 = st.columns(2)
    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p_now * 100, number={"suffix": "%"},
            title={"text": f"P(high-volatility regime), next {H} days"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f4e9c"},
                   "steps": [{"range": [0, lo_step], "color": "#d9efdc"},
                             {"range": [lo_step, hi_step], "color": "#fff1c9"},
                             {"range": [hi_step, 100], "color": "#f9d6d3"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.8,
                                 "value": base * 100}}))
        st.plotly_chart(gauge)
        st.caption("The black marker is the long-run base rate. Green, amber and red bands show below-normal, "
                   "normal and elevated readings relative to it.")
    with g2:
        st.markdown(f"### {level}")
        st.write(blurb)
        st.write(f"As of **{res['as_of'].date()}** the model assigns **{p_now * 100:.0f}%**. "
                 f"The base rate is {base * 100:.0f}% (black marker), so the current reading is "
                 f"**{ratio:.1f}x** the base rate.")

    # ---- 2. Out-of-sample performance
    st.subheader("2. Out-of-sample model performance")
    st.write("ROC AUC measures how well a model ranks high-risk windows above calm ones "
             "(0.5 = no skill, 1.0 = perfect). The baseline assumes recent volatility persists.")
    auc_df = m["ROC AUC"].rename("AUC").reset_index().rename(columns={"index": "Model"})
    fig = px.bar(auc_df, x="Model", y="AUC", range_y=[0, 1], text_auto=".2f")
    fig.add_hline(y=0.5, line_dash="dash", annotation_text="no skill")
    fig.update_layout(title="Out-of-sample ROC AUC (higher is better)")
    st.plotly_chart(fig)
    edge = auc_rf - auc_nv
    if np.isnan(auc_rf) or auc_rf < 0.55:
        st.warning(f"The random forest achieves an AUC of {auc_rf:.2f}, indicating little to no skill. "
                   "Its forecasts should not be relied upon.")
    elif edge > 0.02:
        st.success(f"The random forest (AUC {auc_rf:.2f}) outperforms the volatility-persistence baseline "
                   f"({auc_nv:.2f}), suggesting the additional features add information.")
    else:
        st.info(f"The random forest (AUC {auc_rf:.2f}) beats chance but not the volatility-persistence baseline "
                f"({auc_nv:.2f}). Most of the predictable signal comes from volatility clustering.")
    with st.expander("Full metrics table"):
        st.dataframe(m.round(3))
        st.caption(f"{res['n_obs']} out-of-sample days. Majority-class accuracy baseline: "
                   f"{res['majority_baseline']:.3f}. Brier score: lower is better. "
                   f"Walk-forward TimeSeriesSplit with a gap of {H} days.")

    # ---- 3. Alert back-test
    st.subheader("3. Alert back-test")
    thr = st.slider("Alert threshold (model probability)", 10, 90, 50, 5, format="%d%%") / 100
    alerts = oos_p > thr
    turb = oos_y == 1
    n_alert = int(alerts.sum())
    precision = float(oos_y[alerts].mean()) if n_alert else float("nan")
    recall = float(alerts[turb].mean()) if turb.any() else float("nan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Alerts raised", f"{n_alert} of {len(oos_p)} days")
    c2.metric("Precision", "n/a" if n_alert == 0 else f"{precision * 100:.0f}%",
              help=f"Share of alerts followed by a high-volatility window. Base rate: {base * 100:.0f}%.")
    c3.metric("Recall", "n/a" if np.isnan(recall) else f"{recall * 100:.0f}%",
              help="Share of all high-volatility windows that triggered an alert.")
    st.caption("**Precision:** of the alerts raised, the share followed by a high-volatility window "
               "(compare with the base rate). **Recall:** of all high-volatility windows, the share that "
               "triggered an alert. A higher threshold gives fewer, more reliable alerts but lower recall. "
               "A lower threshold does the reverse.")
    show_n = min(250, len(oos_p))
    pp, yy = oos_p.iloc[-show_n:], oos_y.iloc[-show_n:]
    bumpy = yy[yy == 1].index
    fig = go.Figure()
    fig.add_bar(x=bumpy, y=[1] * len(bumpy), name="Realised high-volatility window",
                marker_color="rgba(200,60,60,0.25)", width=86400000)
    fig.add_scatter(x=pp.index, y=pp, name="Model probability", line=dict(color="#1f4e9c"))
    fig.add_hline(y=thr, line_dash="dash", annotation_text="alert threshold")
    fig.update_layout(title=f"Last {show_n} out-of-sample days: model probability vs realised outcome",
                      yaxis=dict(range=[0, 1.05], tickformat=".0%"), bargap=0)
    st.plotly_chart(fig)
    st.caption("Shaded bars mark days followed by a realised high-volatility window. "
               "A skilful model has its probability line high where the shading is.")

    # ---- 4. Feature attribution
    st.subheader("4. Feature attribution")
    GROUPS = {
        "Drawdown": (["drawdown_63"], "Distance below the 63-day portfolio peak."),
        "Momentum": (["mom_21", "mkt_ret_5"], "21-day portfolio return and 5-day S&P 500 return."),
        "Market stress (VIX)": (["vix", "vix_chg_5"], "VIX level and its 5-day change."),
        "Realised volatility": (["vol_5", "vol_21", "vol_63", "vol_ratio_5_63", "downside_dev_21"],
                                "Rolling volatility, the short-to-long volatility ratio and downside deviation."),
        "Lagged returns": (["ret_0", "ret_lag1", "ret_lag2", "ret_lag3"], "Portfolio returns over the last four days."),
    }
    imp = res["importance"]
    grp = pd.Series({g: float(imp[[f for f in feats if f in imp.index]].sum()) * 100
                     for g, (feats, _) in GROUPS.items()}).sort_values()
    fig = px.bar(grp, orientation="h", labels={"value": "Share of total importance (%)", "index": ""})
    fig.update_layout(title="Feature importance by group", showlegend=False)
    st.plotly_chart(fig)
    for g, (feats, text) in GROUPS.items():
        st.markdown(f"- **{g}** ({grp[g]:.0f}%): {text}")
    st.caption("Impurity-based importance shows what the model relies on, not the direction of the effect. "
               "Correlated features share credit, so the ranking is approximate.")
    with st.expander("Per-feature importances"):
        st.plotly_chart(px.bar(imp, orientation="h", title="Random forest feature importance (impurity-based)",
                               labels={"value": "Importance", "index": ""}))

    # ---- 5. Scenario analysis
    st.subheader("5. Scenario analysis")
    cur_row = res["latest_X"].iloc[0]
    rng = res["ranges"]

    def lims(col, scale=1.0):
        lo, hi = float(rng.loc[0.01, col]) * scale, float(rng.loc[0.99, col]) * scale
        c = float(cur_row[col]) * scale
        return min(lo, c), max(hi, c), c

    lo, hi, c = lims("vix")
    s_vix = st.slider("VIX level", float(np.floor(lo)), float(np.ceil(hi)), float(round(c, 1)), 0.1)
    lo, hi, c = lims("drawdown_63", 100)
    s_dd = st.slider("63-day portfolio drawdown (%)", float(np.floor(lo)), 0.0, float(min(round(c, 1), 0.0)), 0.5)
    lo, hi, c = lims("mkt_ret_5", 100)
    s_mk = st.slider("5-day S&P 500 return (%)", float(np.floor(lo)), float(np.ceil(hi)), float(round(c, 1)), 0.1)
    row = res["latest_X"].copy()
    row["vix"], row["drawdown_63"], row["mkt_ret_5"] = s_vix, s_dd / 100, s_mk / 100
    p_what = float(res["model"].predict_proba(row)[0, 1])
    st.metric(f"Scenario probability of a high-volatility regime (next {H} days)", f"{p_what * 100:.0f}%",
              delta=f"{(p_what - p_now) * 100:+.0f} pp vs current")
    st.caption("Only these three inputs are shocked. All other features are held at current values. "
               "Combinations outside the training distribution may give unreliable estimates.")

# ---- Tab 5: anomalies
with tab5:
    score, flag, z = run_anomaly(rets_cur, holdout, contam)
    weird = -score                      # higher = more anomalous; above 0 = flagged
    recent_w, recent_f = weird.iloc[-holdout:], flag.iloc[-holdout:]

    with st.expander("Methodology", expanded=False):
        st.markdown(
            "**Objective.** Identify trading days whose return pattern across the current holdings is atypical.\n\n"
            "**Model.** An Isolation Forest is fitted on standardised daily returns. Days that are easy to "
            "isolate from the bulk of the data receive a high anomaly score. This is a descriptive tool, not a "
            "forecast.\n\n"
            f"**Validation.** The model is fitted on data before the last **{holdout}** trading days, so the "
            "days shown here are scored out-of-sample. Scores above the dashed line are flagged.")

    st.subheader("1. Anomaly timeline")
    n_flag = int(recent_f.sum())
    top_day = recent_w.idxmax()
    c1, c2, c3 = st.columns(3)
    c1.metric("Days scored", holdout)
    c2.metric("Days flagged", n_flag)
    c3.metric("Most anomalous day", str(top_day.date()))
    fig = go.Figure()
    fig.add_scatter(x=recent_w.index, y=recent_w, name="Anomaly score", line=dict(color="#1f4e9c"))
    fl_days = recent_w[recent_f]
    fig.add_scatter(x=fl_days.index, y=fl_days, mode="markers", name="Flagged",
                    marker=dict(size=10, color="red"))
    fig.add_hline(y=0, line_dash="dash", annotation_text="flag threshold")
    fig.update_layout(title=f"Anomaly score, last {holdout} trading days", yaxis_title="Anomaly score")
    st.plotly_chart(fig)
    st.caption("**Anomaly score:** how unusual a day is relative to the model's learned normal day. Higher is "
               "more unusual. Days above the dashed threshold are flagged, and the share flagged is set by "
               "the anomaly-rate control in the sidebar.")

    st.subheader("2. Attribution by day")
    days = list(recent_w.index)
    pick = st.selectbox("Select date", days, index=days.index(top_day),
                        format_func=lambda d: f"{d.date()}" + ("  (flagged)" if recent_f.loc[d] else ""))
    zz = z.loc[pick].sort_values()
    fig = go.Figure(go.Bar(x=zz.values, y=list(zz.index), orientation="h",
                           marker_color=["#c0392b" if abs(v) >= 2 else "#9aa5b1" for v in zz.values]))
    fig.update_layout(title=f"Z-score by holding on {pick.date()}",
                      xaxis_title="Standard deviations from mean daily return (red: |z| >= 2)")
    st.plotly_chart(fig)
    st.caption("**Z-score:** how many standard deviations a holding's return is from its average. "
               "A magnitude above 2 occurs on roughly 1 day in 20.")
    top = z.loc[pick].abs().idxmax()
    zv, mv = float(z.loc[pick, top]), float(rets_cur.loc[pick, top]) * 100
    az = abs(zv)
    rarity = ("within the normal range" if az < 2 else "unusual (roughly 1 day in 20)" if az < 3
              else "rare (roughly 1 day in 300)" if az < 4 else "extreme")
    st.write(f"On **{pick.date()}** the portfolio returned **{proxy.loc[pick] * 100:+.2f}%**. "
             f"The largest contributor to the anomaly was **{top}** ({mv:+.2f}%), {az:.1f} standard "
             f"deviations from its mean daily return: {rarity}.")

    st.subheader("3. Ten most anomalous days")
    rows = []
    for d, w_ in recent_w.sort_values(ascending=False).head(10).items():
        t = z.loc[d].abs().idxmax()
        rows.append({"date": d.date(), "anomaly score": round(float(w_), 3),
                     "flagged": "Yes" if recent_f.loc[d] else "No", "largest mover": t,
                     "move %": round(float(rets_cur.loc[d, t]) * 100, 2),
                     "z-score": round(float(z.loc[d, t]), 2)})
    st.dataframe(pd.DataFrame(rows))

    check_day = pd.Timestamp("2026-11-02")
    if check_day in recent_w.index:
        rank = int((recent_w > recent_w.loc[check_day]).sum()) + 1
        st.info(f"Validation: Dell fell 7.4% on 2 Nov 2026 (Bloomberg PORT). The model ranks that date "
                f"#{rank} most anomalous of the last {holdout} days and "
                f"{'flagged' if recent_f.loc[check_day] else 'did not flag'} it.")
    with st.expander("Model settings"):
        st.write(f"Isolation Forest, 300 trees, contamination = {contam:.1%}, fitted on standardised daily "
                 f"returns of the current holdings before the last {holdout} days. Anomaly score = negative of "
                 "the decision function; positive values are flagged.")
