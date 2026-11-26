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
with tab1:
    snap_df = pd.DataFrame(SNAPSHOTS).T.fillna(0.0)
    snap_df.index = pd.to_datetime(snap_df.index).date
    st.subheader("Bloomberg weight snapshots (%)")
    st.dataframe(snap_df.round(2))
    first, last = set(SNAPSHOTS[min(SNAPSHOTS)]), set(SNAPSHOTS[max(SNAPSHOTS)])
    st.info(f"Mid-period switch (effective 19 Oct 2026). Sold: {', '.join(sorted(first - last))}. "
            f"Bought: {', '.join(sorted(last - first))}.")
    w_plot = (real_w_w * 100).loc[:, (real_w_w > 0).any()]
    fig = px.area(w_plot, labels={"value": "Weight (%)", "index": "Date", "variable": "Holding"})
    fig.update_layout(title="Daily close weights (drifted between snapshots)")
    st.plotly_chart(fig)
 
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
 
    st.subheader("Reconciliation against Bloomberg 1D returns")
    rows = []
    for d, vals in BBG_1D.items():
        d = pd.Timestamp(d)
        if d not in real_ret.index:
            continue
        for item, bbg in vals.items():
            model = real_ret[d] * 100 if item == "PORTFOLIO" else rets.loc[d, item] * 100
            rows.append({"date": d.date(), "item": item, "Bloomberg %": bbg, "Model %": model})
    rec = pd.DataFrame(rows)
    rec["diff (bp)"] = (rec["Model %"] - rec["Bloomberg %"]) * 100
    st.dataframe(rec.round(2))
    st.caption("Large differences usually mean a wrong ticker or currency in ASSETS, or intraday "
               "trading that the weekly snapshots cannot see.")
 
# ---- Tab 3: risk
with tab3:
    st.subheader("Current holdings, constant-weight back-cast")
    rt = pd.Series(risk_table(proxy, rf_rate))
    pct = [i for i in rt.index if i != "Sharpe ratio"]
    show = pd.Series({k: (f"{v:.2f}" if k == "Sharpe ratio" else f"{v * 100:.2f}%")
                      for k, v in rt.items()}, name="Value", dtype=object)
    st.dataframe(show)
 
    cov = rets_cur.cov() * 252
    w = cur_w[cov.columns].values
    port_vol = float(np.sqrt(w @ cov.values @ w))
    rc = pd.Series(w * (cov.values @ w) / port_vol, index=cov.columns)
    comp = pd.DataFrame({"Weight %": cur_w[cov.columns] * 100,
                         "Share of risk %": rc / port_vol * 100}).round(1)
    st.subheader("Risk contribution vs weight")
    st.dataframe(comp)
    fig = px.imshow(rets_cur.corr().round(2), text_auto=True, zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", title="Correlation of daily returns")
    st.plotly_chart(fig)
 
# ---- Tab 4: risk-regime model
with tab4:
    res = run_regime_model(proxy, vix.reindex(proxy.index).ffill(), mkt, H)
    st.markdown(f"**Target:** will realised volatility over the next **{H} trading days** exceed the "
                f"trailing 75th percentile of past {H}-day volatility? (past-only threshold, "
                f"no look-ahead)")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"P(high-risk regime) as of {res['as_of'].date()}", f"{res['current_prob'] * 100:.0f}%")
    c2.metric("Out-of-sample observations", res["n_obs"])
    c3.metric("High-risk base rate", f"{res['base_rate'] * 100:.0f}%")
    st.subheader("Walk-forward out-of-sample performance")
    st.dataframe(res["metrics"].round(3))
    st.caption(f"Majority-class accuracy baseline: {res['majority_baseline']:.3f}. "
               "AUC of 0.5 means no skill. Validation uses TimeSeriesSplit with a gap of H days.")
    p = res["oos_prob"].iloc[-250:]
    fig = go.Figure()
    fig.add_scatter(x=p.index, y=p, name="OOS P(high risk)")
    hit = res["oos_y"].loc[p.index]
    fig.add_scatter(x=hit[hit == 1].index, y=[1.02] * int((hit == 1).sum()), mode="markers",
                    name="Actual high-risk", marker=dict(symbol="line-ns-open", size=8))
    fig.update_layout(title="Out-of-sample probability, last 250 days", yaxis_range=[0, 1.05])
    st.plotly_chart(fig)
    imp = res["importance"]
    st.plotly_chart(px.bar(imp, orientation="h", title="Random forest feature importance",
                           labels={"value": "Importance", "index": ""}))
 
# ---- Tab 5: anomalies
with tab5:
    score, flag, z = run_anomaly(rets_cur, holdout, contam)
    st.markdown(f"Isolation Forest on standardised daily returns of the current holdings. "
                f"Fitted on data before the last **{holdout}** trading days, so recent days are "
                f"scored out-of-sample.")
    recent = score.iloc[-holdout:]
    fl = flag.iloc[-holdout:]
    fig = go.Figure()
    fig.add_scatter(x=recent.index, y=recent, name="Anomaly score (lower = stranger)")
    fig.add_scatter(x=recent[fl].index, y=recent[fl], mode="markers", name="Flagged",
                    marker=dict(size=10, color="red"))
    fig.update_layout(title="Anomaly score, hold-out window")
    st.plotly_chart(fig)
 
    rows = []
    for d in recent[fl].index:
        top = z.loc[d].abs().idxmax()
        rows.append({"date": d.date(), "score": round(score[d], 3), "largest mover": top,
                     "return %": round(rets_cur.loc[d, top] * 100, 2),
                     "z-score": round(z.loc[d, top], 2)})
    if rows:
        st.subheader("Flagged days")
        st.dataframe(pd.DataFrame(rows))
    else:
        st.write("No days flagged in the hold-out window at this anomaly rate.")
    st.caption("Check: Dell's -7.4% on 2 Nov 2026 (Bloomberg) should rank among the most abnormal days.")
 
