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
st.caption("Bloomberg PORT portfolio ASTDL, tracked 5 Oct to 2 Nov 2026. "
           "Educational prototype, not investment advice.")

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
    with st.expander("Plain-English glossary"):
        st.markdown(
            "- **Volatility:** how much returns swing around. Bigger swings = more risk.\n"
            "- **Drawdown:** how far you are below your recent peak.\n"
            "- **VaR:** a 'bad day' threshold. 95% VaR is exceeded on about 1 day in 20.\n"
            "- **CVaR:** the average loss on those bad days.\n"
            "- **VIX:** the market's fear index.\n"
            "- **Out-of-sample:** tested on data the model never trained on.\n"
            "- **AUC:** how well a model ranks risky days above calm ones (0.5 = coin flip).\n"
            "- **Z-score:** how many typical-sized steps a move is from normal.")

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
ASSET_TYPE = {"ELI LILLY": "Single stocks", "DELL": "Single stocks", "MICROSOFT": "Single stocks",
              "APPLE": "Single stocks", "S&P 500 ETF": "Index funds", "FTSE ALL-WORLD": "Index funds",
              "NASDAQ-100 (EQQQ)": "Index funds", "GOLD ETC": "Gold"}
with tab1:
    iso_dates = sorted(SNAPSHOTS)
    label = {d: pd.Timestamp(d).strftime("%d %b") for d in iso_dates}
    labels = [label[d] for d in iso_dates]

    with st.expander("How to read this tab (plain English)", expanded=True):
        st.markdown(
            "Each bar is **what the portfolio held on one Monday**, taken from your Bloomberg PORT "
            "screenshots. The bar always adds up to 100%, and each coloured block is one holding's share.\n\n"
            "The group **changed holdings in the middle** of the four weeks. The dashed line marks the switch. "
            "Use the toggle to group the blocks by holding or by type, and the table below to compare any "
            "two dates.")

    # find the switch: first snapshot whose set of holdings differs from the one before
    switch = None
    for prev_d, d in zip(iso_dates[:-1], iso_dates[1:]):
        if set(SNAPSHOTS[prev_d]) != set(SNAPSHOTS[d]):
            switch = (prev_d, d)
            break
    if switch:
        prev_d, sw_d = switch
        sold = sorted(set(SNAPSHOTS[prev_d]) - set(SNAPSHOTS[sw_d]))
        bought = sorted(set(SNAPSHOTS[sw_d]) - set(SNAPSHOTS[prev_d]))
        st.info("**The switch (effective " + pd.Timestamp(sw_d).strftime("%d %b %Y") + ")**  \n"
                "Sold: " + ", ".join(f"{n} ({SNAPSHOTS[prev_d][n]:.1f}%)" for n in sold) + "  \n"
                "Bought: " + ", ".join(f"{n} ({SNAPSHOTS[sw_d][n]:.1f}%)" for n in bought))

    view = st.radio("Group the blocks by", ["Individual holding", "Asset type"], horizontal=True)
    key = "Holding" if view == "Individual holding" else "Type"
    rows = [{"Date": label[d], "Holding": n, "Type": ASSET_TYPE[n], "Weight %": w}
            for d, wts in SNAPSHOTS.items() for n, w in wts.items()]
    agg = pd.DataFrame(rows).groupby(["Date", key], sort=False)["Weight %"].sum().reset_index()
    fig = px.bar(agg, x="Date", y="Weight %", color=key, text="Weight %",
                 category_orders={"Date": labels})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="inside")
    fig.update_layout(title="What the portfolio held each Monday (% of portfolio)", barmode="stack",
                      yaxis=dict(range=[0, 100], title="Share of portfolio (%)"), xaxis_title="")
    if switch:
        fig.add_vline(x=labels.index(label[sw_d]) - 0.5, line_dash="dash", annotation_text="Switch")
    st.plotly_chart(fig)

    st.subheader("Compare two dates")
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
        status = ("Bought" if a == 0 else "Sold" if b == 0 else
                  "Up" if ch > 0.05 else "Down" if ch < -0.05 else "Unchanged")
        cmp_rows.append({"Holding": n, f"{label[d_from]} (%)": a, f"{label[d_to]} (%)": b,
                         "Change (pp)": round(ch, 2), "What happened": status})
    st.dataframe(pd.DataFrame(cmp_rows).set_index("Holding"))
    st.caption("Only the switch was a real trade. Small up and down moves are just prices changing, which "
               "shifts each holding's share without anyone buying or selling.")

    with st.expander("Expert view: daily weights drifted between snapshots"):
        w_plot = (real_w_w * 100).loc[:, (real_w_w > 0).any()]
        fig = px.area(w_plot, labels={"value": "Weight (%)", "index": "Date", "variable": "Holding"})
        fig.update_layout(title="Daily close weights used in the performance calculation")
        st.plotly_chart(fig)
        st.write("The performance tab uses these daily weights: they start from each Bloomberg snapshot "
                 "and drift with prices until the next one.")

# ---- Tab 2: performance
with tab2:
    cum = (1 + real_ret_w).cumprod() - 1
    bench_cum = (1 + rets[BENCH].reindex(real_ret_w.index)).cumprod() - 1
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio return", f"{cum.iloc[-1] * 100:.2f}%")
    c2.metric(f"Benchmark ({BENCH})", f"{bench_cum.iloc[-1] * 100:.2f}%")
    c3.metric("Excess return", f"{(cum.iloc[-1] - bench_cum.iloc[-1]) * 100:.2f}%")
    fig = go.Figure()
    fig.add_scatter(x=cum.index, y=cum * 100, name="Portfolio")
    fig.add_scatter(x=bench_cum.index, y=bench_cum * 100, name=BENCH)
    fig.update_layout(title="Cumulative return since 5 Oct close (%)", yaxis_title="%")
    st.plotly_chart(fig)

    contrib = (real_con_w.sum() * 100).sort_values()
    contrib = contrib[contrib != 0]
    fig = px.bar(contrib, orientation="h", labels={"value": "Contribution (pp)", "index": ""})
    fig.update_layout(title="Return contribution by holding (arithmetic, pp)", showlegend=False)
    st.plotly_chart(fig)

    st.subheader("Does our model match Bloomberg?")
    st.write("We recalculate every return ourselves from Yahoo Finance prices. Bloomberg's own 1-day "
             "returns (from your PORT screenshots) are the answer key. If the two agree, our prices and "
             "holdings are right and the rest of the dashboard can be trusted.")

    rows = []
    for d, vals in BBG_1D.items():
        d = pd.Timestamp(d)
        if d not in real_ret.index or d not in rets.index:
            continue
        for item, bbg in vals.items():
            model = real_ret[d] * 100 if item == "PORTFOLIO" else rets.loc[d, item] * 100
            if pd.isna(model):
                continue
            rows.append({"date": d.date(), "item": item, "Bloomberg %": bbg, "Our model %": float(model)})
    rec = pd.DataFrame(rows)

    if rec.empty:
        st.info("None of the Bloomberg reference dates fall inside the downloaded price data.")
    else:
        rec["Gap (bp)"] = (rec["Our model %"] - rec["Bloomberg %"]) * 100
        rec["Verdict"] = rec["Gap (bp)"].abs().apply(
            lambda g: "Match" if g <= 15 else "Close" if g <= 50 else "Check")
        c1, c2, c3 = st.columns(3)
        c1.metric("Returns compared", len(rec))
        c2.metric("Matching within 0.15%", f"{(rec['Gap (bp)'].abs() <= 15).mean() * 100:.0f}%",
                  help="Match = within 15 basis points (0.15%). 1 basis point = 0.01%.")
        c3.metric("Typical gap", f"{rec['Gap (bp)'].abs().median():.0f} bp")

        st.markdown("**Whole portfolio, day by day**")
        pf = rec[rec["item"] == "PORTFOLIO"].drop(columns="item").set_index("date")
        st.dataframe(pf.round(2))

        st.markdown("**Holding by holding**")
        pick_d = st.selectbox("Choose a date", sorted(rec["date"].unique()), format_func=lambda d: str(d))
        sel = rec[(rec["date"] == pick_d) & (rec["item"] != "PORTFOLIO")]
        melt = sel.melt(id_vars="item", value_vars=["Bloomberg %", "Our model %"],
                        var_name="Source", value_name="1-day return (%)")
        fig = px.bar(melt, x="1-day return (%)", y="item", color="Source", orientation="h",
                     barmode="group")
        fig.update_layout(title=f"1-day return on {pick_d}: Bloomberg vs our model", yaxis_title="")
        st.plotly_chart(fig)
        st.dataframe(sel[["item", "Bloomberg %", "Our model %", "Gap (bp)", "Verdict"]]
                     .set_index("item").round(2))
        st.caption("Gap = our model minus Bloomberg, in basis points (1 bp = 0.01%). "
                   "Match: within 15 bp. Close: within 50 bp. Check: larger, so look at that line.")

    with st.expander("Why might the numbers differ?"):
        st.markdown(
            "- **Different fund listing.** Bloomberg's name may map to a slightly different ticker than the "
            "one we chose in `ASSETS`.\n"
            "- **Market hours.** London-listed funds (EQQQ, gold, FTSE All-World) close hours before US stocks, "
            "so a day's move can land on a different date.\n"
            "- **Currency.** Bloomberg shows USD. Sterling-priced funds are converted using that day's FX rate.\n"
            "- **Dividends.** Bloomberg's 'total return' includes dividends. Ours uses adjusted prices, which "
            "should be close but not identical.\n"
            "- **Trades inside the week.** We only see Monday weights, so any midweek trade is invisible.")

# ---- Tab 3: risk
with tab3:
    st.subheader("Current holdings, constant-weight back-cast")
    rt = pd.Series(risk_table(proxy, rf_rate))
    EXPLAIN = {
        "Annualised return": "If the average day repeated for a year, this is the yearly gain or loss.",
        "Annualised volatility": "How much the portfolio typically swings over a year. Higher = bumpier ride.",
        "Sharpe ratio": "Return per unit of risk. Above 1 is decent, below 0 means it lost to cash.",
        "Max drawdown": "The worst fall from a peak to a trough in this history.",
        "1-day VaR 95%": "On 19 days out of 20 you lose less than this in a day.",
        "1-day VaR 99%": "On 99 days out of 100 you lose less than this in a day.",
        "1-day CVaR 95%": "On the worst 1-in-20 days, this is the average loss.",
    }
    show = pd.DataFrame({
        "Value": [f"{v:.2f}" if k == "Sharpe ratio" else f"{v * 100:.2f}%" for k, v in rt.items()],
        "What it means": [EXPLAIN.get(k, "") for k in rt.index]}, index=rt.index)
    st.dataframe(show)

    cov = rets_cur.cov() * 252
    w = cur_w[cov.columns].values
    port_vol = float(np.sqrt(w @ cov.values @ w))
    rc = pd.Series(w * (cov.values @ w) / port_vol, index=cov.columns)
    comp = pd.DataFrame({"Weight %": cur_w[cov.columns] * 100,
                         "Share of risk %": rc / port_vol * 100}).round(1)
    st.subheader("Risk contribution vs weight")
    st.dataframe(comp)
    st.caption("If a holding's share of risk is much bigger than its weight, it drives the portfolio's "
               "swings more than its size suggests.")
    fig = px.imshow(rets_cur.corr().round(2), text_auto=True, zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", title="Correlation of daily returns")
    st.plotly_chart(fig)

# ---- Tab 4: risk-regime model
with tab4:
    res = run_regime_model(proxy, vix.reindex(proxy.index).ffill(), mkt, H)
    p_now, base = res["current_prob"], res["base_rate"]
    oos_p, oos_y = res["oos_prob"], res["oos_y"]
    m = res["metrics"]
    auc_rf, auc_lr, auc_nv = m["ROC AUC"].tolist()

    with st.expander("How to read this tab (plain English)", expanded=True):
        st.markdown(
            f"**The question:** will the next **{H} trading days** be unusually bumpy for this portfolio?\n\n"
            f"**What 'bumpy' means:** daily swings over the next {H} days are bigger than in 75% of past "
            f"{H}-day windows. By design, roughly 1 window in 4 counts as bumpy.\n\n"
            f"**How the model decides:** a random forest (many simple decision trees that vote) looks at "
            f"13 clues: recent losses, trend, the VIX fear index, past choppiness and yesterday's moves.\n\n"
            f"**How we check it honestly:** we replay history, always training on the past only and "
            f"testing on days the model never saw. That is what *out-of-sample* means.")

    # ---- 1. Today's reading
    st.subheader("1. Today's reading")
    ratio = p_now / base if base > 0 else float("nan")
    if ratio < 0.7:
        level, blurb = "Calmer than usual", "The clues look quiet. Setups like this were followed by bumpy weeks less often than normal."
    elif ratio < 1.4:
        level, blurb = "About normal", "The clues look typical. Nothing stands out either way."
    else:
        level, blurb = "Elevated", "The clues look stressed. Setups like this were followed by bumpy weeks more often than normal."
    lo_step, hi_step = min(base * 70, 100), min(base * 140, 100)
    g1, g2 = st.columns(2)
    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p_now * 100, number={"suffix": "%"},
            title={"text": f"Chance of a bumpy next {H} days"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f4e9c"},
                   "steps": [{"range": [0, lo_step], "color": "#d9efdc"},
                             {"range": [lo_step, hi_step], "color": "#fff1c9"},
                             {"range": [hi_step, 100], "color": "#f9d6d3"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.8,
                                 "value": base * 100}}))
        st.plotly_chart(gauge)
    with g2:
        st.markdown(f"### {level}")
        st.write(blurb)
        st.write(f"As of **{res['as_of'].date()}** the model says **{p_now * 100:.0f}%**. "
                 f"The black line on the dial ({base * 100:.0f}%) is the normal rate, so today is "
                 f"**{ratio:.1f}x normal**.")

    # ---- 2. Does it work?
    st.subheader("2. Does the model actually work?")
    st.write("AUC scores how well a model ranks bumpy days above calm ones. "
             "**0.5 = coin flip, 1.0 = perfect.** The simple baseline just assumes recent choppiness continues.")
    auc_df = m["ROC AUC"].rename("AUC").reset_index().rename(columns={"index": "Model"})
    fig = px.bar(auc_df, x="Model", y="AUC", range_y=[0, 1], text_auto=".2f")
    fig.add_hline(y=0.5, line_dash="dash", annotation_text="coin flip")
    fig.update_layout(title="Out-of-sample AUC (higher is better)")
    st.plotly_chart(fig)
    edge = auc_rf - auc_nv
    if np.isnan(auc_rf) or auc_rf < 0.55:
        st.warning(f"Honest result: the forest scores {auc_rf:.2f}, barely better than a coin flip. "
                   "The model is not reliable on this data.")
    elif edge > 0.02:
        st.success(f"Yes. The forest scores {auc_rf:.2f}, ahead of the simple baseline ({auc_nv:.2f}). "
                   "The extra clues add real information.")
    else:
        st.info(f"Partly. The forest scores {auc_rf:.2f}, better than a coin flip but no better than the "
                f"simple baseline ({auc_nv:.2f}). Volatility mostly persists, and the ML adds little on top.")
    with st.expander("Expert view: full metrics table"):
        st.dataframe(m.round(3))
        st.caption(f"{res['n_obs']} out-of-sample days. Majority-class accuracy baseline: "
                   f"{res['majority_baseline']:.3f}. Brier score: lower is better. "
                   f"Walk-forward TimeSeriesSplit with a gap of {H} days.")

    # ---- 3. Replay with alert threshold
    st.subheader("3. Replay: would the alerts have helped?")
    thr = st.slider("Raise an alert when the model's chance is above...", 10, 90, 50, 5, format="%d%%") / 100
    alerts = oos_p > thr
    turb = oos_y == 1
    n_alert = int(alerts.sum())
    precision = float(oos_y[alerts].mean()) if n_alert else float("nan")
    recall = float(alerts[turb].mean()) if turb.any() else float("nan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Alerts raised", f"{n_alert} of {len(oos_p)} days")
    c2.metric("Alerts followed by a bumpy stretch",
              "n/a" if n_alert == 0 else f"{precision * 100:.0f}%",
              help=f"Pure chance would give about {base * 100:.0f}%.")
    c3.metric("Bumpy stretches it caught",
              "n/a" if np.isnan(recall) else f"{recall * 100:.0f}%")
    st.caption("Raise the line and you get fewer, more reliable alerts but miss more. "
               "Lower it and you catch more but get more false alarms.")
    show_n = min(250, len(oos_p))
    pp, yy = oos_p.iloc[-show_n:], oos_y.iloc[-show_n:]
    bumpy = yy[yy == 1].index
    fig = go.Figure()
    fig.add_bar(x=bumpy, y=[1] * len(bumpy), name="Actually bumpy",
                marker_color="rgba(200,60,60,0.25)", width=86400000)
    fig.add_scatter(x=pp.index, y=pp, name="Model's chance", line=dict(color="#1f4e9c"))
    fig.add_hline(y=thr, line_dash="dash", annotation_text="alert line")
    fig.update_layout(title=f"Last {show_n} out-of-sample days: model vs what really happened",
                      yaxis=dict(range=[0, 1.05], tickformat=".0%"), bargap=0)
    st.plotly_chart(fig)
    st.caption("Pink = days that really were followed by a bumpy stretch. "
               "A good model has its blue line high where the pink is.")

    # ---- 4. What drives it
    st.subheader("4. What is the model looking at?")
    GROUPS = {
        "Recent losses": (["drawdown_63"],
                          "How far the portfolio sits below its 63-day peak. Falls tend to breed more swings."),
        "Trend": (["mom_21", "mkt_ret_5"],
                  "The portfolio's 21-day return and the S&P 500's 5-day return."),
        "Fear gauge (VIX)": (["vix", "vix_chg_5"],
                             "The market's fear index and how fast it has moved."),
        "Past choppiness": (["vol_5", "vol_21", "vol_63", "vol_ratio_5_63", "downside_dev_21"],
                            "How much the portfolio has swung recently, and how much of that was on the downside."),
        "Latest daily moves": (["ret_0", "ret_lag1", "ret_lag2", "ret_lag3"],
                               "Returns on each of the last four days."),
    }
    imp = res["importance"]
    grp = pd.Series({g: float(imp[[f for f in feats if f in imp.index]].sum()) * 100
                     for g, (feats, _) in GROUPS.items()}).sort_values()
    fig = px.bar(grp, orientation="h", labels={"value": "Share of the model's decision (%)", "index": ""})
    fig.update_layout(title="Which clues matter most (grouped)", showlegend=False)
    st.plotly_chart(fig)
    for g, (feats, text) in GROUPS.items():
        st.markdown(f"- **{g}** ({grp[g]:.0f}%): {text}")
    st.caption("Importance shows what the model relies on, not whether the clue pushes risk up or down, "
               "and correlated clues share credit, so treat the ranking as approximate.")
    with st.expander("Expert view: per-feature importances"):
        st.plotly_chart(px.bar(imp, orientation="h", title="Random forest feature importance (impurity-based)",
                               labels={"value": "Importance", "index": ""}))

    # ---- 5. What-if
    st.subheader("5. Try it yourself: what if markets get scarier?")
    cur_row = res["latest_X"].iloc[0]
    rng = res["ranges"]

    def lims(col, scale=1.0):
        lo, hi = float(rng.loc[0.01, col]) * scale, float(rng.loc[0.99, col]) * scale
        c = float(cur_row[col]) * scale
        return min(lo, c), max(hi, c), c

    lo, hi, c = lims("vix")
    s_vix = st.slider("VIX (market fear index)", float(np.floor(lo)), float(np.ceil(hi)), float(round(c, 1)), 0.1)
    lo, hi, c = lims("drawdown_63", 100)
    s_dd = st.slider("Portfolio drawdown over 63 days (%)", float(np.floor(lo)), 0.0, float(min(round(c, 1), 0.0)), 0.5)
    lo, hi, c = lims("mkt_ret_5", 100)
    s_mk = st.slider("S&P 500 return over 5 days (%)", float(np.floor(lo)), float(np.ceil(hi)), float(round(c, 1)), 0.1)
    row = res["latest_X"].copy()
    row["vix"], row["drawdown_63"], row["mkt_ret_5"] = s_vix, s_dd / 100, s_mk / 100
    p_what = float(res["model"].predict_proba(row)[0, 1])
    st.metric(f"Model's chance of a bumpy next {H} days", f"{p_what * 100:.0f}%",
              delta=f"{(p_what - p_now) * 100:+.0f} points vs today")
    st.caption("Only these three clues change. Everything else stays at today's value. "
               "Unusual combinations the model rarely saw can give odd answers.")

# ---- Tab 5: anomalies
with tab5:
    score, flag, z = run_anomaly(rets_cur, holdout, contam)
    weird = -score                      # higher = stranger; above 0 = flagged
    recent_w, recent_f = weird.iloc[-holdout:], flag.iloc[-holdout:]

    with st.expander("How to read this tab (plain English)", expanded=True):
        st.markdown(
            "**The question:** was a given day *unusual* for this portfolio?\n\n"
            "**What the model does:** an Isolation Forest learns what a normal day looks like across all "
            "your holdings together. Days that are easy to 'isolate' from the crowd are strange. "
            "It does not predict anything. It looks back and flags.\n\n"
            f"**How we check it honestly:** the model learned only from days before the last **{holdout}**, "
            "so the days you see below were judged by a model that had never seen them.\n\n"
            "**Weirdness score:** higher means stranger. Anything above the dashed line is flagged.")

    st.subheader("1. The last days at a glance")
    n_flag = int(recent_f.sum())
    top_day = recent_w.idxmax()
    c1, c2, c3 = st.columns(3)
    c1.metric("Days checked", holdout)
    c2.metric("Days flagged as unusual", n_flag)
    c3.metric("Weirdest day", str(top_day.date()))
    fig = go.Figure()
    fig.add_scatter(x=recent_w.index, y=recent_w, name="Weirdness", line=dict(color="#1f4e9c"))
    fl_days = recent_w[recent_f]
    fig.add_scatter(x=fl_days.index, y=fl_days, mode="markers", name="Flagged",
                    marker=dict(size=10, color="red"))
    fig.add_hline(y=0, line_dash="dash", annotation_text="flag line (above = unusual)")
    fig.update_layout(title="Weirdness score, last days", yaxis_title="Weirdness")
    st.plotly_chart(fig)

    st.subheader("2. Day detective")
    days = list(recent_w.index)
    pick = st.selectbox("Pick a day to investigate", days, index=days.index(top_day),
                        format_func=lambda d: f"{d.date()}" + ("  (flagged)" if recent_f.loc[d] else ""))
    zz = z.loc[pick].sort_values()
    fig = go.Figure(go.Bar(x=zz.values, y=list(zz.index), orientation="h",
                           marker_color=["#c0392b" if abs(v) >= 2 else "#9aa5b1" for v in zz.values]))
    fig.update_layout(title=f"How strange was each holding on {pick.date()}?",
                      xaxis_title="Standard deviations from a normal day (red = unusual)")
    st.plotly_chart(fig)
    top = z.loc[pick].abs().idxmax()
    zv, mv = float(z.loc[pick, top]), float(rets_cur.loc[pick, top]) * 100
    az = abs(zv)
    rarity = ("an ordinary move" if az < 2 else "unusual, roughly 1 day in 20" if az < 3
              else "rare, roughly 1 day in 300" if az < 4 else "extremely rare")
    st.write(f"On **{pick.date()}** the portfolio moved **{proxy.loc[pick] * 100:+.2f}%**. "
             f"The biggest oddity was **{top}**, which moved **{mv:+.2f}%**: {az:.1f} standard deviations "
             f"from its normal day, {rarity}.")

    st.subheader("3. Leaderboard: the 10 weirdest days")
    rows = []
    for d, w_ in recent_w.sort_values(ascending=False).head(10).items():
        t = z.loc[d].abs().idxmax()
        rows.append({"date": d.date(), "weirdness": round(float(w_), 3),
                     "flagged": "Yes" if recent_f.loc[d] else "No", "biggest mover": t,
                     "move %": round(float(rets_cur.loc[d, t]) * 100, 2),
                     "z-score": round(float(z.loc[d, t]), 2)})
    st.dataframe(pd.DataFrame(rows))

    check_day = pd.Timestamp("2026-11-02")
    if check_day in recent_w.index:
        rank = int((recent_w > recent_w.loc[check_day]).sum()) + 1
        st.info(f"Sanity check: Dell fell 7.4% on 2 Nov 2026 (Bloomberg). The model ranks that day "
                f"#{rank} weirdest of the last {holdout}, and "
                f"{'flagged' if recent_f.loc[check_day] else 'did not flag'} it.")
    with st.expander("Expert view: settings"):
        st.write(f"Isolation Forest, 300 trees, contamination = {contam:.1%}, fitted on standardised daily "
                 f"returns of the current holdings before the last {holdout} days. Weirdness = minus the "
                 "model's decision function; positive means flagged.")
