"""EDA Studio — interactive Exploratory Data Analysis app.
Run:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import analysis as A

HERE = Path(__file__).parent
SAMPLE = HERE / "sample_retail_orders.csv"
PALETTE = px.colors.qualitative.Set2
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE

st.set_page_config(page_title="EDA Studio", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%);
       color:white; padding:1.3rem 1.6rem; border-radius:18px; margin-bottom:1rem;
       box-shadow:0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color:white; margin:0; font-size:1.9rem; font-weight:800; letter-spacing:-.5px;}
.hero p {margin:.25rem 0 0 0; opacity:.92; font-size:.98rem;}
.card {background:#ffffff; border:1px solid #e7e7f3; border-radius:14px; padding:.9rem 1rem;
       box-shadow:0 2px 10px rgba(30,30,80,.04); height:100%;}
.card .lbl {font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; color:#6b7280; font-weight:600;}
.card .val {font-size:1.6rem; font-weight:800; color:#1f2937; line-height:1.2;}
.card .sub {font-size:.8rem; color:#6b7280;}
.q {background:#f7f7ff; border-left:4px solid #6366f1; border-radius:10px; padding:.6rem .9rem; margin:.35rem 0;}
.q .tag {display:inline-block; font-size:.68rem; font-weight:700; color:#4f46e5; background:#e0e7ff;
         padding:1px 8px; border-radius:999px; margin-right:6px; text-transform:uppercase;}
.q .where {float:right; font-size:.75rem; color:#6b7280;}
.insight {background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:.55rem .85rem; margin:.3rem 0;}
.verdict-yes {background:#ecfdf5; border:1px solid #6ee7b7; border-radius:12px; padding:.9rem 1rem;}
.verdict-no {background:#fff7ed; border:1px solid #fdba74; border-radius:12px; padding:.9rem 1rem;}
.sev-High {color:#b91c1c; font-weight:700;} .sev-Medium {color:#c2410c; font-weight:700;} .sev-Low {color:#2563eb; font-weight:700;}
div[data-testid="stTabs"] button p {font-size:.98rem; font-weight:600;}
section[data-testid="stSidebar"] {background:#fafaff;}
</style>
""", unsafe_allow_html=True)

_chart_n = [0]


def show(fig, height=None):
    """Render a plotly figure with consistent styling and a unique key."""
    _chart_n[0] += 1
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), font=dict(size=12),
                      title_font=dict(size=15), legend=dict(orientation="h", y=-0.18))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=f"chart_{_chart_n[0]}")


def card(col, label, value, sub=""):
    col.markdown(f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def md_bold(text: str) -> str:
    """Convert **bold** markdown to HTML (needed inside custom HTML blocks)."""
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def verdict(sig: bool, text: str):
    st.markdown(f'<div class="{"verdict-yes" if sig else "verdict-no"}">{text}</div>', unsafe_allow_html=True)


def plot_sample(d: pd.DataFrame, n=20000):
    return d.sample(n, random_state=0) if len(d) > n else d


# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Reading file…")
def load(raw: bytes, name: str) -> pd.DataFrame:
    return A.read_file(raw, name)


@st.cache_data(show_spinner="Applying fixes…")
def prepare(df: pd.DataFrame, fixes: tuple) -> tuple[pd.DataFrame, list[str]]:
    return A.apply_fixes(df, dict(fixes))


@st.cache_data(show_spinner="Scanning for data issues…")
def issues_for(df: pd.DataFrame):
    roles = A.column_roles(df)
    return A.find_issues(df, roles)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 📁 1 · Load data")
    up = st.file_uploader("Upload a dataset", type=["csv", "txt", "xlsx", "xls", "json", "parquet"],
                          help="CSV delimiters are detected automatically.")
    if up is not None:
        raw_df = load(up.getvalue(), up.name)
        src_name = up.name
    else:
        raw_df = load(SAMPLE.read_bytes(), SAMPLE.name)
        src_name = SAMPLE.name
        st.info("Using the built-in **sample retail dataset**. Upload your own file to analyse it.", icon="💡")

    st.markdown("### 🧹 2 · Quick fixes")
    st.caption("Toggle cleaning steps and watch every tab update.")
    f_types = st.toggle("Auto-detect dates & numeric text", value=True)
    f_text = st.toggle("Standardise text labels", value=False, help="Trim spaces & merge case variants, e.g. 'north ' → 'North'")
    f_dupes = st.toggle("Remove duplicate rows", value=False)
    f_const = st.toggle("Drop constant columns", value=False)
    f_invalid = st.toggle("Blank out impossible values", value=False, help="Negative prices/quantities, ages > 110")
    f_missing = st.selectbox("Missing values", ["Keep as is", "Impute (median / mode)", "Drop rows with any missing"])
    fixes = (("types", f_types), ("text", f_text), ("dupes", f_dupes), ("constant", f_const),
             ("invalid", f_invalid), ("missing", f_missing))
    df_full, fix_log = prepare(raw_df, fixes)

    roles_full = A.column_roles(df_full)
    L_full = A.role_lists(df_full, roles_full)

    st.markdown("### 🎯 3 · Focus")
    cand = L_full["num"] + L_full["cat"]
    default_t = next((c for k in ("target", "revenue", "sales", "amount", "price", "label", "survived", "churn")
                      for c in cand if k in c.lower()), None)
    target = st.selectbox("Key / target variable (optional)", ["(none)"] + cand,
                          index=(cand.index(default_t) + 1) if default_t else 0,
                          help="Used to generate questions and insights.")
    target = None if target == "(none)" else target

    with st.expander("🔍 Filter rows"):
        fcol = st.selectbox("Filter column", ["(no filter)"] + L_full["group"] + L_full["num"] + L_full["dates"])
        df = df_full
        if fcol != "(no filter)":
            s = df_full[fcol]
            if fcol in L_full["group"]:
                opts = sorted(s.dropna().unique().tolist(), key=str)
                pick = st.multiselect("Keep values", opts, default=opts)
                df = df_full[s.isin(pick)]
            elif fcol in L_full["dates"]:
                lo, hi = s.min().date(), s.max().date()
                rng = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
                if isinstance(rng, (tuple, list)) and len(rng) == 2:
                    df = df_full[(s >= pd.Timestamp(rng[0])) & (s <= pd.Timestamp(rng[1]) + pd.Timedelta(days=1))]
            else:
                lo, hi = float(s.min()), float(s.max())
                r = st.slider("Range", lo, hi, (lo, hi))
                df = df_full[s.between(*r) | s.isna()]
        st.caption(f"{len(df):,} of {len(df_full):,} rows kept")

    st.markdown("### ⚙️ 4 · Settings")
    alpha = st.select_slider("Significance level α", [0.01, 0.05, 0.10], value=0.05)

roles = A.column_roles(df)
L = A.role_lists(df, roles)
issues = issues_for(df)
score = A.health_score(issues)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(f"""<div class="hero"><h1>🔎 EDA Studio</h1>
<p>Exploratory data analysis for <b>{src_name}</b>: ask questions, explore the structure, find patterns
and anomalies, test hypotheses and catch data issues, all in one place.</p></div>""", unsafe_allow_html=True)

if df.empty:
    st.error("No rows to analyse. Relax the filter or change the missing-value setting.")
    st.stop()

if fix_log:
    with st.expander(f"✅ {len(fix_log)} quick fixes applied", expanded=False):
        for line in fix_log:
            st.markdown(f"- {line}")

tabs = st.tabs(["🏠 Overview", "🧬 Structure", "📊 Distributions", "📈 Trends & Patterns",
                "🚨 Anomalies", "🧪 Hypothesis Tests", "🩺 Data Issues"])

# =========================================================================== #
# 1. OVERVIEW
# =========================================================================== #
with tabs[0]:
    c = st.columns(6)
    card(c[0], "Rows", f"{len(df):,}", f"{len(raw_df):,} in raw file")
    card(c[1], "Columns", df.shape[1], f"{len(L['num'])} numeric · {len(L['cat'])} categorical")
    miss_pct = df.isna().mean().mean() * 100
    card(c[2], "Missing cells", f"{miss_pct:.1f}%", f"{int(df.isna().sum().sum()):,} cells")
    dup = int(df.duplicated().sum())
    card(c[3], "Duplicate rows", f"{dup:,}", f"{dup / len(df) * 100:.1f}% of rows")
    card(c[4], "Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.2f} MB", f"{len(L['dates'])} date column(s)")
    color = "#16a34a" if score >= 80 else "#ea580c" if score >= 55 else "#dc2626"
    card(c[5], "Data health", f'<span style="color:{color}">{score}/100</span>',
         f"{(issues['Severity'] == 'High').sum() if not issues.empty else 0} high-severity issues")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("❓ Questions to ask this dataset")
        st.caption("Generated from the variables. Each one points to the tab that answers it.")
        for theme, q, where in A.generate_questions(df, roles, L, target):
            q_html = md_bold(q)
            st.markdown(f'<div class="q"><span class="tag">{theme}</span>{q_html}'
                        f'<span class="where">→ {where}</span></div>', unsafe_allow_html=True)
        with st.expander("✍️ Add your own questions (saved in the report)"):
            st.text_area("One per line", key="user_qs", height=100,
                         placeholder="e.g. Do weekend orders have higher revenue?")
    with right:
        st.subheader("💡 Key findings")
        st.caption("Computed automatically. Check each one in the detailed tabs.")
        for i in A.auto_insights(df, roles, L, target):
            st.markdown(f'<div class="insight">{md_bold(i)}</div>', unsafe_allow_html=True)
        st.subheader("🩺 Top issues")
        if issues.empty:
            st.success("No data-quality issues detected.")
        else:
            for _, r in issues.head(5).iterrows():
                st.markdown(f'<span class="sev-{r.Severity}">● {r.Severity}</span> &nbsp;**{r.Issue}** in '
                            f'`{r.Column}`: {r.Details}', unsafe_allow_html=True)

    st.subheader("👀 Data preview")
    n_show = st.segmented_control("Rows", ["Head", "Tail", "Random sample"], default="Head", key="prev_mode")
    view = df.head(15) if n_show == "Head" else df.tail(15) if n_show == "Tail" else df.sample(min(15, len(df)), random_state=1)
    st.dataframe(view, width="stretch", hide_index=False)

    # ---- downloadable report ----
    def build_report() -> str:
        lines = [f"# EDA Report: {src_name}", f"_Generated {dt.datetime.now():%Y-%m-%d %H:%M}_", "",
                 "## Dataset", f"- Rows: {len(df):,}  |  Columns: {df.shape[1]}",
                 f"- Missing cells: {miss_pct:.2f}%  |  Duplicate rows: {dup}", f"- Data health score: {score}/100", ""]
        if fix_log:
            lines += ["## Cleaning applied"] + [f"- {x.replace('**', '')}" for x in fix_log] + [""]
        lines += ["## Questions"] + [f"- [{t}] {q.replace('**', '')}" for t, q, _ in A.generate_questions(df, roles, L, target)]
        uq = st.session_state.get("user_qs", "").strip()
        if uq:
            lines += [f"- [User] {x}" for x in uq.splitlines() if x.strip()]
        lines += ["", "## Key findings"] + [f"- {x.replace('**', '')}" for x in A.auto_insights(df, roles, L, target)]
        lines += ["", "## Variables", A.variable_table(df, roles).to_markdown(index=False), ""]
        if L["num"]:
            lines += ["## Numeric summary", A.numeric_summary(df, L["num"]).to_markdown(), ""]
        lines += ["## Data issues"]
        lines += [issues.to_markdown(index=False) if not issues.empty else "No issues detected."]
        return "\n".join(lines)

    c1, c2, _ = st.columns([1, 1, 3])
    try:
        c1.download_button("📄 Download EDA report (.md)", build_report(), file_name="eda_report.md",
                           mime="text/markdown", width="stretch")
    except ImportError:
        c1.caption("Install `tabulate` to enable the report download.")
    c2.download_button("💾 Download cleaned data (.csv)", df.to_csv(index=False), file_name="cleaned_data.csv",
                       mime="text/csv", width="stretch")

# =========================================================================== #
# 2. STRUCTURE
# =========================================================================== #
with tabs[1]:
    st.subheader("Variables & data types")
    vt = A.variable_table(df, roles)
    st.dataframe(vt, width="stretch", hide_index=True, height=min(38 * len(vt) + 40, 520),
                 column_config={"Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100,
                                                                             format="%.1f%%")})
    st.caption("**Role** is inferred: Numeric = continuous measure · Numeric (discrete) = ≤10 integer levels · "
               "Binary = 2 levels · Categorical = ≤50 labels · ID / Free text = mostly unique values · "
               "Constant = a single value.")
    c1, c2 = st.columns(2)
    with c1:
        rc = pd.Series(roles).value_counts().reset_index()
        rc.columns = ["Role", "Columns"]
        show(px.pie(rc, names="Role", values="Columns", hole=.5, title="Variable roles"), 340)
    with c2:
        dc = df.dtypes.astype(str).value_counts().reset_index()
        dc.columns = ["dtype", "Columns"]
        show(px.bar(dc, x="dtype", y="Columns", text="Columns", title="Pandas storage dtypes",
                    color="dtype"), 340)

    if L["num"]:
        st.subheader("Numeric summary statistics")
        st.dataframe(A.numeric_summary(df, L["num"]).style.format(precision=2)
                     .background_gradient(subset=["skew"], cmap="RdBu_r", vmin=-3, vmax=3),
                     width="stretch")
    cats = L["cat"] + [c for c, r in roles.items() if r == "High-cardinality text"]
    if cats:
        st.subheader("Categorical summary")
        rows = []
        for ccol in cats:
            vc = df[ccol].value_counts()
            rows.append({"Variable": ccol, "Levels": df[ccol].nunique(), "Most frequent": str(vc.index[0]),
                         "Top share %": round(vc.iloc[0] / vc.sum() * 100, 1),
                         "Least frequent": str(vc.index[-1]), "Rare levels (<1%)": int((vc / vc.sum() < 0.01).sum()),
                         "Missing": int(df[ccol].isna().sum())})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("🗂️ Browse the full dataset"):
        st.dataframe(df, width="stretch", height=420)

# =========================================================================== #
# 3. DISTRIBUTIONS
# =========================================================================== #
with tabs[2]:
    mode = st.segmented_control("View", ["Single variable deep-dive", "All numeric at a glance",
                                         "All categorical at a glance"], default="Single variable deep-dive",
                                key="dist_mode")
    if mode == "Single variable deep-dive":
        options = L["num"] + L["group"] + L["dates"]
        options = list(dict.fromkeys(options))
        col = st.selectbox("Choose a variable", options,
                           index=options.index(target) if target in options else 0, key="dist_col")
        s = df[col].dropna()
        if col in L["num"]:
            sk, ku = s.skew(), s.kurtosis()
            m = st.columns(7)
            for box, (lbl, val) in zip(m, [("Mean", s.mean()), ("Median", s.median()), ("Std dev", s.std()),
                                          ("Min", s.min()), ("Max", s.max()), ("Skewness", sk), ("Kurtosis", ku)]):
                box.metric(lbl, f"{val:,.2f}", border=True)
            c1, c2 = st.columns([1.6, 1])
            with c1:
                bins = st.slider("Bins", 10, 120, 40, key="bins")
                log_x = st.checkbox("Log scale (helps with skewed data)", key="logx")
                fig = px.histogram(df, x=col, nbins=bins, marginal="box", title=f"Distribution of {col}",
                                   log_x=log_x and (s > 0).all())
                fig.add_vline(s.mean(), line_dash="dash", line_color="#dc2626", annotation_text="mean")
                fig.add_vline(s.median(), line_dash="dot", line_color="#16a34a", annotation_text="median")
                show(fig, 430)
            with c2:
                (osm, osr), (slope, inter, _) = stats.probplot(s.sample(min(len(s), 5000), random_state=0))
                qq = go.Figure()
                qq.add_scatter(x=osm, y=osr, mode="markers", marker=dict(size=4, color="#6366f1"), name="data")
                qq.add_scatter(x=osm, y=slope * osm + inter, mode="lines", line=dict(color="#dc2626"), name="normal")
                qq.update_layout(title="Q-Q plot vs normal", xaxis_title="Theoretical quantiles",
                                 yaxis_title="Sample quantiles", showlegend=False)
                show(qq, 430)
            np_ = A.normality(s.values)
            sw = np_.get("Shapiro-Wilk", np.nan)
            st.markdown(f"**Interpretation:** `{col}` is **{A.skew_label(sk)}** (skew = {sk:.2f}); "
                        f"{'heavy tails / outlier-prone' if ku > 3 else 'tails close to normal'} (excess kurtosis = {ku:.2f}). "
                        f"Shapiro-Wilk p = {A.fmt_p(sw)} → "
                        f"{'**not normal**, so prefer median/IQR and non-parametric tests' if sw < alpha else 'consistent with normality'}."
                        + (" Mean > median also points to a right tail." if s.mean() > s.median() * 1.1 else ""))
        elif col in L["dates"]:
            freq = st.segmented_control("Granularity", ["D", "W", "MS", "QS"], default="W",
                                        format_func={"D": "Day", "W": "Week", "MS": "Month", "QS": "Quarter"}.get,
                                        key="date_freq")
            cnt = s.dt.to_period(freq.replace("S", "") if freq != "W" else "W").value_counts().sort_index()
            show(px.bar(x=cnt.index.astype(str), y=cnt.values, labels={"x": col, "y": "Records"},
                        title=f"Records per period: {col}"), 400)
            c1, c2 = st.columns(2)
            with c1:
                dow = s.dt.day_name().value_counts().reindex(
                    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).fillna(0)
                show(px.bar(x=dow.index, y=dow.values, labels={"x": "", "y": "Records"}, title="By day of week"), 320)
            with c2:
                mon = s.dt.month_name().value_counts().reindex(pd.date_range("2000-01-01", periods=12, freq="MS").month_name()).fillna(0)
                show(px.bar(x=mon.index, y=mon.values, labels={"x": "", "y": "Records"}, title="By month"), 320)
        else:
            vc = df[col].value_counts(dropna=False)
            vcd = pd.DataFrame({"Value": vc.index.astype(str), "Count": vc.values,
                                "Percent": (vc.values / vc.sum() * 100).round(2)})
            m = st.columns(4)
            m[0].metric("Levels", df[col].nunique(), border=True)
            m[1].metric("Most frequent", str(vc.index[0]), border=True)
            m[2].metric("Top share", f"{vcd.Percent.iloc[0]:.1f}%", border=True)
            m[3].metric("Missing", int(df[col].isna().sum()), border=True)
            c1, c2 = st.columns([1.6, 1])
            with c1:
                show(px.bar(vcd.head(25), x="Value", y="Count", text="Percent", color="Value",
                            title=f"Frequency of {col} (top 25)").update_traces(texttemplate="%{text}%")
                     .update_layout(showlegend=False), 420)
            with c2:
                show(px.pie(vcd.head(10), names="Value", values="Count", hole=.45, title="Share (top 10)"), 420)
            rare = vcd[vcd.Percent < 1]
            if len(rare):
                st.warning(f"{len(rare)} rare level(s) under 1%: consider grouping them into 'Other'.")
    elif mode == "All numeric at a glance":
        if not L["num"]:
            st.info("No numeric variables.")
        cols = st.columns(3)
        for i, ccol in enumerate(L["num"]):
            with cols[i % 3]:
                sk = df[ccol].skew()
                show(px.histogram(df, x=ccol, nbins=30, title=f"{ccol}  ·  skew {sk:.2f}",
                                  color_discrete_sequence=[PALETTE[i % len(PALETTE)]]), 260)
        if L["num"]:
            z = df[L["num"]].apply(lambda x: (x - x.mean()) / x.std())
            show(px.box(z.melt(var_name="Variable", value_name="z-score"), x="Variable", y="z-score",
                        title="Standardised box plots (compare spread & outliers on one scale)"), 420)
    else:
        cats = L["group"]
        if not cats:
            st.info("No categorical variables.")
        cols = st.columns(3)
        for i, ccol in enumerate(cats):
            with cols[i % 3]:
                vc = df[ccol].value_counts().head(10)
                show(px.bar(x=vc.index.astype(str), y=vc.values, labels={"x": "", "y": "Count"},
                            title=f"{ccol} ({df[ccol].nunique()} levels)",
                            color_discrete_sequence=[PALETTE[i % len(PALETTE)]]), 280)

# =========================================================================== #
# 4. TRENDS & PATTERNS
# =========================================================================== #
with tabs[3]:
    sec = st.segmented_control("Analysis", ["Correlations", "Time trends", "Relationships",
                                            "Group patterns", "Category × Category"],
                               default="Correlations", key="trend_sec")
    if sec == "Correlations":
        if len(L["num_all"]) < 2:
            st.info("Need at least two numeric variables.")
        else:
            c1, c2 = st.columns([1, 3])
            meth = c1.radio("Method", ["pearson", "spearman", "kendall"],
                            captions=["linear", "monotonic, robust", "rank, small n"])
            vars_ = c2.multiselect("Variables", L["num_all"], default=L["num_all"][:12])
            if len(vars_) >= 2:
                corr = df[vars_].corr(method=meth)
                mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
                show(px.imshow(corr.mask(mask), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                               title=f"{meth.title()} correlation matrix", aspect="auto"), 520)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Strongest relationships**")
                    st.dataframe(A.top_pairs(corr, 10), width="stretch", hide_index=True)
                with c2:
                    if target in vars_:
                        tc = corr[target].drop(target).sort_values(key=abs, ascending=True)
                        show(px.bar(x=tc.values, y=tc.index, orientation="h", color=tc.values,
                                    color_continuous_scale="RdBu_r", range_color=[-1, 1],
                                    labels={"x": "correlation", "y": ""},
                                    title=f"Correlation with {target}"), 360)
                st.caption("Correlation ≠ causation. Pearson is sensitive to outliers; if Spearman is much stronger, "
                           "the relationship is monotonic but non-linear, or outliers are distorting it.")
    elif sec == "Time trends":
        if not L["dates"]:
            st.info("No date column detected. Turn on *Auto-detect dates* in the sidebar, or upload data with dates.")
        else:
            c = st.columns(5)
            dcol = c[0].selectbox("Date", L["dates"])
            metric = c[1].selectbox("Metric", ["(record count)"] + L["num_all"],
                                    index=(L["num_all"].index(target) + 1) if target in L["num_all"] else 0)
            agg = c[2].selectbox("Aggregate", ["sum", "mean", "median", "max"], disabled=metric == "(record count)")
            freq = c[3].selectbox("Period", ["D", "W", "MS", "QS"], index=2,
                                  format_func={"D": "Daily", "W": "Weekly", "MS": "Monthly", "QS": "Quarterly"}.get)
            split = c[4].selectbox("Split by", ["(none)"] + [g for g in L["cat"] if df[g].nunique() <= 8])
            d = df.dropna(subset=[dcol]).copy()
            keys = [pd.Grouper(key=dcol, freq=freq)] + ([split] if split != "(none)" else [])
            if metric == "(record count)":
                ts = d.groupby(keys).size().rename("value").reset_index()
            else:
                ts = d.groupby(keys)[metric].agg(agg).rename("value").reset_index()
            label = "records" if metric == "(record count)" else f"{agg} of {metric}"
            fig = px.line(ts, x=dcol, y="value", color=None if split == "(none)" else split, markers=True,
                          title=f"{label.capitalize()} over time", labels={"value": label})
            if split == "(none)" and len(ts) >= 4:
                ts["roll"] = ts["value"].rolling(3, min_periods=1).mean()
                fig.add_scatter(x=ts[dcol], y=ts["roll"], mode="lines", line=dict(dash="dash", color="#db2777"),
                                name="3-period rolling avg")
                x = np.arange(len(ts))
                slope, inter, r, p, _ = stats.linregress(x, ts["value"].fillna(0))
                fig.add_scatter(x=ts[dcol], y=inter + slope * x, mode="lines", line=dict(color="#9ca3af"), name="linear trend")
            show(fig, 440)
            if split == "(none)" and len(ts) >= 4:
                first, last = ts["value"].iloc[0], ts["value"].iloc[-1]
                chg = (last - first) / first * 100 if first else np.nan
                k = st.columns(4)
                k[0].metric("Trend slope / period", f"{slope:,.2f}", border=True)
                k[1].metric("Trend significance (p)", A.fmt_p(p), border=True)
                k[2].metric("First → last period", f"{chg:+.1f}%" if not np.isnan(chg) else "n/a", border=True)
                k[3].metric("Peak period", str(pd.Timestamp(ts.loc[ts['value'].idxmax(), dcol]).date()), border=True)
                verdict(p < alpha, f"{'📈 Significant' if p < alpha else '➖ No significant'} linear trend "
                                   f"(p = {A.fmt_p(p)}, R² = {r ** 2:.2f}).")
            st.markdown("#### Seasonality")
            c1, c2 = st.columns(2)
            val = d[metric] if metric != "(record count)" else pd.Series(1, index=d.index)
            fn = "sum" if metric == "(record count)" else agg
            with c1:
                mon = val.groupby(d[dcol].dt.month).agg(fn)
                show(px.bar(x=pd.to_datetime(mon.index, format="%m").strftime("%b"), y=mon.values,
                            labels={"x": "", "y": label}, title="By month of year"), 320)
            with c2:
                dw = val.groupby(d[dcol].dt.dayofweek).agg(fn)
                show(px.bar(x=[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i] for i in dw.index], y=dw.values,
                            labels={"x": "", "y": label}, title="By day of week"), 320)
    elif sec == "Relationships":
        if len(L["num_all"]) < 2:
            st.info("Need at least two numeric variables.")
        else:
            c = st.columns(4)
            x = c[0].selectbox("X axis", L["num_all"], index=0)
            ylist = [v for v in L["num_all"] if v != x]
            y = c[1].selectbox("Y axis", ylist, index=ylist.index(target) if target in ylist else 0)
            color = c[2].selectbox("Colour by", ["(none)"] + [g for g in L["group"] if df[g].nunique() <= 12])
            trend = c[3].selectbox("Trendline", ["ols", "lowess", "(none)"])
            d = plot_sample(df)
            fig = px.scatter(d, x=x, y=y, color=None if color == "(none)" else color, opacity=.65,
                             trendline=None if trend == "(none)" else trend, title=f"{y} vs {x}",
                             marginal_x="histogram", marginal_y="box")
            show(fig, 520)
            res = A.correlation_test(df, x, y)
            if res:
                st.markdown(f"Pearson r = **{res['pearson']:.3f}** · Spearman ρ = **{res['spearman']:.3f}** · n = {res['n']:,}")
            with st.expander("🔲 Scatter-matrix of several variables"):
                pm = st.multiselect("Variables (2–5)", L["num_all"], default=L["num_all"][:4], max_selections=5)
                if len(pm) >= 2:
                    show(px.scatter_matrix(plot_sample(df, 3000), dimensions=pm,
                                           color=None if color == "(none)" else color, opacity=.5), 650)
    elif sec == "Group patterns":
        if not L["num"] or not L["group"]:
            st.info("Need a numeric and a categorical variable.")
        else:
            c = st.columns(4)
            num = c[0].selectbox("Numeric", L["num_all"], index=L["num_all"].index(target) if target in L["num_all"] else 0)
            grp = c[1].selectbox("Group by", [g for g in L["group"] if g != num])
            kind = c[2].selectbox("Chart", ["Box", "Violin", "Mean ± 95% CI", "Strip"])
            topn = c[3].slider("Max groups", 2, 30, 12)
            top = df[grp].value_counts().index[:topn]
            d = df[df[grp].isin(top)]
            order = d.groupby(grp)[num].median().sort_values(ascending=False).index.tolist()
            co = {grp: order}
            if kind == "Box":
                fig = px.box(d, x=grp, y=num, color=grp, category_orders=co, points="outliers")
            elif kind == "Violin":
                fig = px.violin(d, x=grp, y=num, color=grp, box=True, category_orders=co)
            elif kind == "Strip":
                fig = px.strip(plot_sample(d, 5000), x=grp, y=num, color=grp, category_orders=co)
            else:
                g = d.groupby(grp)[num].agg(["mean", "std", "count"]).reindex(order)
                g["ci"] = 1.96 * g["std"] / np.sqrt(g["count"])
                fig = px.bar(g.reset_index(), x=grp, y="mean", error_y="ci", color=grp)
            fig.update_layout(title=f"{num} by {grp}", showlegend=False)
            show(fig, 460)
            summ = d.groupby(grp)[num].agg(["count", "mean", "median", "std", "min", "max"]).reindex(order)
            st.dataframe(summ.style.format(precision=2).background_gradient(subset=["mean"], cmap="Purples"),
                         width="stretch")
            st.caption("Want to know whether these differences are real or due to chance? → **🧪 Hypothesis Tests**.")
    else:
        if len(L["group"]) < 2:
            st.info("Need two categorical variables.")
        else:
            c = st.columns(3)
            a = c[0].selectbox("Rows", L["group"], index=0)
            b = c[1].selectbox("Columns", [g for g in L["group"] if g != a], index=0)
            norm = c[2].selectbox("Show", ["Row %", "Column %", "Counts"])
            ct = pd.crosstab(df[a], df[b])
            if norm == "Row %":
                ct = (ct.div(ct.sum(1), axis=0) * 100).round(1)
            elif norm == "Column %":
                ct = (ct.div(ct.sum(0), axis=1) * 100).round(1)
            show(px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Purples",
                           title=f"{a} × {b} ({norm})"), 460)
            show(px.histogram(df, x=a, color=b, barnorm="percent" if norm != "Counts" else None,
                              title=f"Composition of {a} by {b}"), 380)

# =========================================================================== #
# 5. ANOMALIES
# =========================================================================== #
with tabs[4]:
    if not L["num"]:
        st.info("No numeric variables to scan.")
    else:
        c = st.columns([1.2, 1, 2])
        method = c[0].selectbox("Detection method", ["IQR", "Z-score", "Modified Z (MAD)"],
                                help="IQR: Tukey fences. Z: distance from the mean in SDs. "
                                     "Modified Z: median/MAD based, robust to the outliers themselves.")
        default_k = {"IQR": 1.5, "Z-score": 3.0, "Modified Z (MAD)": 3.5}[method]
        k = c[1].number_input("Threshold", 0.5, 10.0, default_k, 0.5)
        c[2].markdown("<br>", unsafe_allow_html=True)
        c[2].caption("IQR 1.5 = mild, 3 = extreme · Z 3 ≈ 0.3% if normal · Modified Z 3.5 is the usual cut-off")
        ot = A.outlier_table(df, L["num"], method, k)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown("**Univariate outliers by variable**")
            st.dataframe(ot, width="stretch", hide_index=True,
                         column_config={"Outlier %": st.column_config.ProgressColumn(min_value=0, max_value=max(ot["Outlier %"].max(), 1) if not ot.empty else 1, format="%.2f%%")})
        with c2:
            if not ot.empty:
                show(px.bar(ot, x="Variable", y="Outlier %", text="Outliers", color="Outlier %",
                            color_continuous_scale="OrRd", title="Share of outliers"), 330)

        col = st.selectbox("Inspect a variable", L["num"], index=L["num"].index(target) if target in L["num"] else 0, key="out_col")
        s = df[col].dropna()
        mask, lo, hi = A.outlier_mask(s, method, k)
        d = df.loc[s.index].assign(_flag=np.where(mask, "Outlier", "Normal"))
        c1, c2 = st.columns(2)
        with c1:
            fig = px.strip(plot_sample(d), y=col, color="_flag", color_discrete_map={"Outlier": "#dc2626", "Normal": "#94a3b8"},
                           title=f"{col}: {int(mask.sum())} outliers ({mask.mean() * 100:.1f}%)")
            fig.add_hline(hi, line_dash="dash", annotation_text=f"upper {hi:.2f}")
            fig.add_hline(lo, line_dash="dash", annotation_text=f"lower {lo:.2f}")
            show(fig, 420)
        with c2:
            fig = px.histogram(d, x=col, color="_flag", nbins=50, color_discrete_map={"Outlier": "#dc2626", "Normal": "#94a3b8"},
                               title="Where the outliers sit", barmode="overlay")
            show(fig, 420)
        flagged = df.loc[mask[mask].index].sort_values(col, ascending=False)
        with st.expander(f"📋 {len(flagged)} flagged rows for {col}", expanded=False):
            st.dataframe(flagged, width="stretch")
            st.download_button("Download flagged rows", flagged.to_csv(index=False), f"outliers_{col}.csv", "text/csv")

        st.markdown("---")
        st.markdown("#### 🧭 Multivariate anomalies (Mahalanobis distance)")
        st.caption("Finds rows whose *combination* of values is unusual even if no single value is extreme.")
        mv = st.multiselect("Variables", L["num"], default=L["num"][:min(5, len(L['num']))], key="mv")
        if len(mv) >= 2:
            md, thr = A.mahalanobis(df, mv)
            flag = md > thr
            dd = df.loc[md.index].assign(MD=md.values, Anomaly=np.where(flag, "Anomaly", "Normal"))
            c1, c2 = st.columns(2)
            with c1:
                f = px.scatter(dd.reset_index(), x="index", y="MD", color="Anomaly",
                               color_discrete_map={"Anomaly": "#dc2626", "Normal": "#94a3b8"},
                               title=f"Mahalanobis D² per row ({int(flag.sum())} anomalies, χ² 99.9% cut-off)")
                f.add_hline(thr, line_dash="dash")
                show(f, 400)
            with c2:
                f = px.scatter(plot_sample(dd), x=mv[0], y=mv[1], color="Anomaly",
                               color_discrete_map={"Anomaly": "#dc2626", "Normal": "#94a3b8"},
                               title=f"{mv[1]} vs {mv[0]} with anomalies highlighted")
                show(f, 400)
            with st.expander("Top anomalous rows"):
                st.dataframe(dd.sort_values("MD", ascending=False).head(25), width="stretch")

        if L["dates"]:
            st.markdown("---")
            st.markdown("#### ⏱️ Time-series anomalies")
            c = st.columns(4)
            dcol = c[0].selectbox("Date", L["dates"], key="ts_d")
            met = c[1].selectbox("Metric", ["(record count)"] + L["num_all"], key="ts_m",
                                 index=(L["num_all"].index(target) + 1) if target in L["num_all"] else 0)
            win = c[2].slider("Rolling window (days)", 3, 60, 14)
            zt = c[3].slider("Z threshold", 1.5, 5.0, 3.0, .5)
            d = df.dropna(subset=[dcol]).set_index(dcol).sort_index()
            ser = (d.resample("D").size() if met == "(record count)" else d[met].resample("D").sum()).astype(float)
            rm = ser.rolling(win, center=True, min_periods=3).mean()
            rs = ser.rolling(win, center=True, min_periods=3).std()
            zz = (ser - rm) / rs
            an = ser[zz.abs() > zt]
            f = go.Figure()
            f.add_scatter(x=ser.index, y=ser.values, mode="lines", name="daily", line=dict(color="#94a3b8"))
            f.add_scatter(x=rm.index, y=rm.values, mode="lines", name="rolling mean", line=dict(color="#6366f1"))
            f.add_scatter(x=rm.index, y=(rm + zt * rs).values, mode="lines", name="band", line=dict(width=0), showlegend=False)
            f.add_scatter(x=rm.index, y=(rm - zt * rs).values, mode="lines", fill="tonexty", line=dict(width=0),
                          fillcolor="rgba(99,102,241,.12)", name=f"±{zt}σ band")
            f.add_scatter(x=an.index, y=an.values, mode="markers", marker=dict(color="#dc2626", size=9), name="anomaly")
            f.update_layout(title=f"Daily {'records' if met == '(record count)' else met}: {len(an)} anomalous days")
            show(f, 420)

# =========================================================================== #
# 6. HYPOTHESIS TESTS
# =========================================================================== #
with tabs[5]:
    st.caption(f"Pick a question type. The app checks the assumptions, chooses a suitable test, and explains "
               f"the result in plain language (α = {alpha}, adjustable in the sidebar).")
    test = st.pills("What do you want to test?",
                    ["Numeric across groups", "Two categorical variables", "Correlation between numerics",
                     "Normality", "One-sample mean"], default="Numeric across groups", key="test_type")

    if test == "Numeric across groups":
        if not L["num_all"] or not L["group"]:
            st.info("Need a numeric and a grouping variable.")
        else:
            c = st.columns(3)
            num = c[0].selectbox("Numeric variable", L["num_all"],
                                 index=L["num_all"].index(target) if target in L["num_all"] else 0, key="h_num")
            grp = c[1].selectbox("Grouping variable", [g for g in L["group"] if g != num], key="h_grp")
            levels = df[grp].value_counts().index.tolist()
            sel = c[2].multiselect("Groups to compare", levels, default=levels[:min(6, len(levels))], key=f"h_lv_{grp}")
            st.markdown(f"**H₀:** the distribution / mean of `{num}` is the same for all selected `{grp}` groups.  \n"
                        f"**H₁:** at least one group differs.")
            if len(sel) < 2:
                st.warning("Select at least two groups.")
            else:
                res = A.compare_groups(df, num, grp, sel, alpha)
                if res is None:
                    st.warning("Not enough data in the selected groups (need ≥3 per group).")
                else:
                    sig = res["rec_p"] < alpha
                    en, ev, el = res["effect"]
                    verdict(sig, f"<b>{'✅ Reject H₀' if sig else '❎ Fail to reject H₀'}</b> using <b>{res['rec']}</b> "
                                 f"(p = {A.fmt_p(res['rec_p'])}). "
                                 + (f"<code>{num}</code> differs significantly across <code>{grp}</code>. "
                                    if sig else f"No significant difference in <code>{num}</code> across <code>{grp}</code>. ")
                                 + f"Effect size {en} = {ev:.3f} (<b>{el}</b>).")
                    st.write("")
                    c1, c2 = st.columns([1.3, 1])
                    with c1:
                        d = df[df[grp].isin(sel)]
                        show(px.box(d, x=grp, y=num, color=grp, points="outliers", title=f"{num} by {grp}")
                             .update_layout(showlegend=False), 420)
                    with c2:
                        st.markdown("**Assumption checks**")
                        st.markdown(
                            f"- Normality within groups (Shapiro-Wilk): {'✅ all normal' if res['all_normal'] else '⚠️ violated'}"
                            + (" — but every group has n ≥ 30, so the CLT makes parametric tests acceptable" if (not res['all_normal'] and res['large']) else "")
                            + f"\n- Equal variances (Levene p = {A.fmt_p(res['levene'])}): {'✅ yes' if res['equal_var'] else '⚠️ no, so a Welch-type test is used'}"
                            + f"\n- Path chosen: **{'parametric' if res['parametric'] else 'non-parametric'}** → **{res['rec']}**")
                        st.dataframe(res["tests"].style.format({"Statistic": "{:.3f}", "p-value": A.fmt_p}),
                                     width="stretch", hide_index=True)
                    st.markdown("**Group summary**")
                    st.dataframe(res["summary"].style.format({"Mean": "{:.3f}", "Median": "{:.3f}", "Std": "{:.3f}",
                                                              "Shapiro p": A.fmt_p}), width="stretch", hide_index=True)
                    if res["posthoc"] is not None:
                        st.markdown("**Post-hoc pairwise comparisons** (Bonferroni-corrected): which groups differ?")
                        st.dataframe(res["posthoc"].style.format({"Mean A": "{:.3f}", "Mean B": "{:.3f}",
                                                                  "p (Bonferroni)": A.fmt_p}), width="stretch", hide_index=True)

    elif test == "Two categorical variables":
        if len(L["group"]) < 2:
            st.info("Need two categorical variables.")
        else:
            c = st.columns(2)
            a = c[0].selectbox("Variable A", L["group"], key="c_a")
            b = c[1].selectbox("Variable B", [g for g in L["group"] if g != a], key="c_b")
            st.markdown(f"**H₀:** `{a}` and `{b}` are independent.  **H₁:** they are associated.")
            res = A.chi_square(df, a, b)
            if res is None:
                st.warning("Not enough levels to test.")
            else:
                use_fisher = res["fisher_p"] is not None and res["low_exp"] > 20
                p = res["fisher_p"] if use_fisher else res["p"]
                sig = p < alpha
                verdict(sig, f"<b>{'✅ Reject H₀' if sig else '❎ Fail to reject H₀'}</b> using "
                             f"<b>{'Fisher exact test' if use_fisher else 'Chi-square test of independence'}</b> "
                             f"(χ² = {res['chi2']:.2f}, df = {res['dof']}, p = {A.fmt_p(p)}). "
                             f"Cramér's V = {res['v']:.3f} (<b>{A.effect_label(res['v'], 'v')}</b> association).")
                if res["low_exp"] > 20:
                    st.warning(f"{res['low_exp']:.0f}% of cells have an expected count below 5, so the chi-square "
                               "approximation may be unreliable. Merge rare levels.")
                c1, c2 = st.columns(2)
                with c1:
                    show(px.imshow(res["ct"], text_auto=True, aspect="auto", color_continuous_scale="Purples",
                                   title="Observed counts"), 420)
                with c2:
                    show(px.imshow(res["resid"].round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                                   zmin=-4, zmax=4, title="Standardised residuals (|r| > 2 = notable)"), 420)
                st.caption("Residuals show *where* the association comes from: blue cells occur more often than "
                           "independence predicts, red cells less often.")

    elif test == "Correlation between numerics":
        if len(L["num_all"]) < 2:
            st.info("Need two numeric variables.")
        else:
            c = st.columns(2)
            x = c[0].selectbox("Variable X", L["num_all"], key="r_x")
            y = c[1].selectbox("Variable Y", [v for v in L["num_all"] if v != x], key="r_y")
            st.markdown(f"**H₀:** no correlation between `{x}` and `{y}` (ρ = 0).")
            res = A.correlation_test(df, x, y)
            if res:
                nx = A.normality(df[x].dropna().values).get("Shapiro-Wilk", 0)
                ny = A.normality(df[y].dropna().values).get("Shapiro-Wilk", 0)
                use_s = nx < alpha or ny < alpha
                r, p = (res["spearman"], res["sp"]) if use_s else (res["pearson"], res["p"])
                sig = p < alpha
                verdict(sig, f"<b>{'✅ Significant' if sig else '❎ No significant'}</b> "
                             f"{'positive' if r > 0 else 'negative'} correlation: "
                             f"{'Spearman ρ' if use_s else 'Pearson r'} = {r:.3f}, p = {A.fmt_p(p)} "
                             f"(<b>{A.effect_label(r, 'r')}</b>; n = {res['n']:,}). "
                             + ("Spearman is used because at least one variable is not normal." if use_s else ""))
                c1, c2 = st.columns([1.4, 1])
                with c1:
                    show(px.scatter(plot_sample(df), x=x, y=y, trendline="ols", opacity=.6,
                                    title=f"{y} vs {x}"), 420)
                with c2:
                    st.dataframe(res["table"].style.format({"Value": "{:.4f}", "p-value": A.fmt_p}),
                                 width="stretch", hide_index=True)
                    st.markdown(f"- R² (linear) = **{res['pearson'] ** 2:.3f}**, so {res['pearson'] ** 2 * 100:.1f}% of the variance is shared.")
                    if abs(res["pearson"] - res["spearman"]) > 0.15:
                        st.warning("Pearson and Spearman disagree noticeably, which points to outliers or a non-linear relationship.")
                    if res["n"] > 2000 and abs(r) < 0.1 and sig:
                        st.info("Statistically significant but negligible: with a large n, tiny effects become 'significant'.")

    elif test == "Normality":
        if not L["num"]:
            st.info("No numeric variables.")
        else:
            col = st.selectbox("Variable", L["num"], key="n_col")
            tf = st.radio("Transform", ["None", "log(x+1)", "sqrt", "Box-Cox"], horizontal=True)
            s = df[col].dropna().astype(float)
            if tf != "None" and (s < 0).any():
                st.warning("Negative values exist, so the transform is applied to x − min(x).")
                s = s - s.min()
            if tf == "log(x+1)":
                s = np.log1p(s)
            elif tf == "sqrt":
                s = np.sqrt(s)
            elif tf == "Box-Cox":
                s = pd.Series(stats.boxcox(s + 1e-9 if (s <= 0).any() else s)[0])
            st.markdown(f"**H₀:** `{col}`{'' if tf == 'None' else f' ({tf})'} comes from a normal distribution.")
            res = A.normality(s.values)
            tbl = pd.DataFrame({"Test": res.keys(), "p-value": res.values()})
            tbl["Normal at α?"] = np.where(tbl["p-value"] > alpha, "✅ yes", "❌ no")
            normal = all(v > alpha for v in res.values())
            verdict(not normal, f"<b>{'❌ Not normal' if not normal else '✅ Consistent with normality'}</b>: "
                                f"skew = {s.skew():.2f}, excess kurtosis = {s.kurtosis():.2f}. "
                                + ("Use non-parametric tests or try a transform." if not normal else "Parametric tests are appropriate."))
            c1, c2, c3 = st.columns([1, 1.2, 1.2])
            c1.dataframe(tbl.style.format({"p-value": A.fmt_p}), hide_index=True, width="stretch")
            with c2:
                show(px.histogram(s, nbins=40, title="Histogram").update_layout(showlegend=False), 360)
            with c3:
                (osm, osr), (sl, it, _) = stats.probplot(s.sample(min(len(s), 5000), random_state=0))
                f = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", marker=dict(size=4)),
                               go.Scatter(x=osm, y=sl * osm + it, mode="lines", line=dict(color="red"))])
                show(f.update_layout(title="Q-Q plot", showlegend=False), 360)
            st.caption("With large samples (n > ~5,000) formal tests flag tiny deviations, so rely on the Q-Q plot too.")

    else:
        if not L["num_all"]:
            st.info("No numeric variables.")
        else:
            c = st.columns(3)
            col = c[0].selectbox("Variable", L["num_all"], key="o_col")
            s = df[col].dropna().astype(float)
            mu0 = c[1].number_input("Hypothesised mean μ₀", value=float(round(s.mean(), 2)))
            alt = c[2].selectbox("Alternative", ["two-sided", "greater", "less"])
            st.markdown(f"**H₀:** mean of `{col}` = {mu0}.  **H₁:** mean {'≠' if alt == 'two-sided' else '>' if alt == 'greater' else '<'} {mu0}.")
            t = stats.ttest_1samp(s, mu0, alternative=alt)
            w = stats.wilcoxon(s - mu0, alternative=alt) if (s - mu0).abs().sum() > 0 else None
            ci = stats.t.interval(1 - alpha, len(s) - 1, loc=s.mean(), scale=stats.sem(s))
            sig = t.pvalue < alpha
            verdict(sig, f"<b>{'✅ Reject H₀' if sig else '❎ Fail to reject H₀'}</b>: one-sample t-test t = {t.statistic:.3f}, "
                         f"p = {A.fmt_p(t.pvalue)}. Sample mean = {s.mean():.3f}; {int((1 - alpha) * 100)}% CI "
                         f"[{ci[0]:.3f}, {ci[1]:.3f}]" + (f". Wilcoxon signed-rank (robust) p = {A.fmt_p(w.pvalue)}." if w else "."))
            f = px.histogram(s, nbins=40, title=f"{col} with hypothesised mean")
            f.add_vline(mu0, line_color="red", annotation_text="μ₀")
            f.add_vrect(ci[0], ci[1], fillcolor="green", opacity=.15, annotation_text="CI of mean")
            show(f.update_layout(showlegend=False), 380)

# =========================================================================== #
# 7. DATA ISSUES
# =========================================================================== #
with tabs[6]:
    if issues.empty:
        st.success("🎉 No data-quality issues detected.")
    else:
        c = st.columns(4)
        card(c[0], "Health score", f"{score}/100", "100 = no issues found")
        for box, sev in zip(c[1:], ["High", "Medium", "Low"]):
            card(box, f"{sev} severity", int((issues["Severity"] == sev).sum()), "issues")
        st.write("")
        sev_pick = st.pills("Show severity", ["High", "Medium", "Low"], selection_mode="multi",
                            default=["High", "Medium", "Low"], key="sev")
        view = issues[issues["Severity"].isin(sev_pick or [])].copy()
        view["Severity"] = view["Severity"].map({"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🔵 Low"})
        st.dataframe(view, width="stretch", hide_index=True, height=min(36 * len(view) + 40, 560),
                     column_config={"Details": st.column_config.TextColumn(width="large"),
                                    "Recommendation": st.column_config.TextColumn(width="large")})
        st.download_button("⬇️ Download issue log (.csv)", issues.to_csv(index=False), "data_issues.csv", "text/csv")
        st.info("💡 Many of these can be fixed instantly with the **Quick fixes** in the sidebar. Toggle them and the "
                "issue list updates live.")

    st.markdown("---")
    st.markdown("#### 🕳️ Missing-value analysis")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        st.success("No missing values.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            show(px.bar(x=miss.index, y=(miss / len(df) * 100).values, text=miss.values,
                        labels={"x": "", "y": "% missing"}, title="Missing values per column"), 360)
        with c2:
            samp = df[miss.index].isna().sample(min(len(df), 400), random_state=0).sort_index().astype(int)
            show(px.imshow(samp.T, aspect="auto", color_continuous_scale=[[0, "#eef2ff"], [1, "#dc2626"]],
                           title="Missingness map (red = missing, sampled rows)").update_coloraxes(showscale=False), 360)
        if len(miss) >= 2:
            mc = df[miss.index].isna().astype(int).corr()
            show(px.imshow(mc, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           title="Do columns go missing together? (nullity correlation)"), 360)
        st.markdown("**Is the missingness random?** Each test compares other variables between rows where the value "
                    "is missing and rows where it is present (Mann-Whitney). A low p-value suggests data is *not* "
                    "missing completely at random (MCAR), so simple deletion could bias results.")
        md = A.missingness_dependence(df, L["num"])
        if not md.empty:
            md["Verdict"] = np.where(md["p (Bonferroni)"] < alpha, "⚠️ depends (not MCAR)", "✅ looks random")
            st.dataframe(md.head(15).style.format({"Mean when missing": "{:.2f}", "Mean when present": "{:.2f}",
                                                   "p-value": A.fmt_p, "p (Bonferroni)": A.fmt_p}),
                         width="stretch", hide_index=True)

    st.markdown("#### ✅ Validation checklist")
    checks = {
        "No duplicate rows": df.duplicated().sum() == 0,
        "No constant columns": all(df[c].nunique() > 1 for c in df.columns),
        "No missing values": df.isna().sum().sum() == 0,
        "Consistent category labels": issues.empty or not (issues["Issue"] == "Inconsistent labels").any(),
        "No impossible values": issues.empty or not issues["Issue"].isin(["Impossible negative values", "Out-of-range values"]).any(),
        "Correct data types (dates/numbers parsed)": issues.empty or not issues["Issue"].isin(["Numbers stored as text", "Dates stored as text"]).any(),
        "No severe multicollinearity": issues.empty or not (issues["Issue"] == "Multicollinearity").any(),
    }
    cc = st.columns(2)
    for i, (k_, ok) in enumerate(checks.items()):
        cc[i % 2].markdown(f"{'✅' if ok else '❌'} {k_}")
