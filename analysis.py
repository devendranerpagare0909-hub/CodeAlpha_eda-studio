"""Core EDA logic. Pure pandas / scipy (no Streamlit), so it can be tested
and reused on its own."""
from __future__ import annotations

import io
import re
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

POSITIVE_HINTS = re.compile(
    r"(price|qty|quantity|amount|revenue|sales|age|count|cost|days|duration|"
    r"weight|height|income|salary|fare|units|total|volume|distance)", re.I)


# --------------------------------------------------------------------------- #
# Loading & type inference
# --------------------------------------------------------------------------- #
def read_file(raw: bytes, name: str) -> pd.DataFrame:
    name = name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    if name.endswith(".json"):
        return pd.read_json(io.BytesIO(raw))
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode file")


def detect_text_numbers(df: pd.DataFrame) -> list[str]:
    """Object columns that are really numbers stored as text."""
    out = []
    for c in df.select_dtypes(include="object").columns:
        nn = df[c].dropna().astype(str).str.replace(r"[,\s$₹€£%]", "", regex=True)
        if len(nn) == 0:
            continue
        ok = pd.to_numeric(nn, errors="coerce").notna().mean()
        if ok >= 0.9:
            out.append(c)
    return out


def detect_text_dates(df: pd.DataFrame) -> list[str]:
    """Object columns that look like dates."""
    out = []
    for c in df.select_dtypes(include="object").columns:
        nn = df[c].dropna().astype(str)
        if len(nn) == 0:
            continue
        sample = nn.sample(min(len(nn), 500), random_state=0)
        if not sample.str.contains(r"[-/:]|\d{4}", regex=True).mean() > 0.9:
            continue
        if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.5:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9:
            out.append(c)
    return out


def column_roles(df: pd.DataFrame) -> dict:
    """Assign a semantic role to every column."""
    n = max(len(df), 1)
    roles = {}
    for c in df.columns:
        s = df[c]
        nu = s.nunique(dropna=True)
        if nu <= 1:
            roles[c] = "Constant"
        elif pd.api.types.is_datetime64_any_dtype(s):
            roles[c] = "Datetime"
        elif nu == 2:
            roles[c] = "Binary"
        elif pd.api.types.is_numeric_dtype(s):
            roles[c] = "Numeric (discrete)" if (nu <= 10 and np.allclose(s.dropna() % 1, 0)) else "Numeric"
        elif nu / n > 0.9 and nu > 50:
            roles[c] = "ID / Free text"
        elif nu > 50:
            roles[c] = "High-cardinality text"
        else:
            roles[c] = "Categorical"
    return roles


def role_lists(df: pd.DataFrame, roles: dict) -> dict:
    num = [c for c, r in roles.items() if r.startswith("Numeric")]
    num_all = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and roles[c] != "Constant"]
    cat = [c for c, r in roles.items() if r in ("Categorical", "Binary")]
    group = cat + [c for c, r in roles.items() if r == "Numeric (discrete)"]
    dates = [c for c, r in roles.items() if r == "Datetime"]
    ids = [c for c, r in roles.items() if r == "ID / Free text"]
    return dict(num=num, num_all=num_all, cat=cat, group=group, dates=dates, ids=ids)


# --------------------------------------------------------------------------- #
# Cleaning ("quick fixes")
# --------------------------------------------------------------------------- #
def standardize_categories(s: pd.Series) -> tuple[pd.Series, int]:
    """Trim whitespace and merge case variants into the most frequent spelling."""
    s2 = s.copy()
    mask = s2.notna()
    s2[mask] = s2[mask].astype(str).str.strip()
    key = s2[mask].str.lower()
    canon = s2[mask].groupby(key).agg(lambda x: x.value_counts().index[0])
    new = key.map(canon)
    changed = int((new != s[mask]).sum())
    s2[mask] = new
    return s2, changed


def apply_fixes(df: pd.DataFrame, fixes: dict) -> tuple[pd.DataFrame, list[str]]:
    log = []
    d = df.copy()
    if fixes.get("types"):
        for c in detect_text_numbers(d):
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(r"[,\s$₹€£%]", "", regex=True), errors="coerce")
            log.append(f"Converted **{c}** from text to number")
        for c in detect_text_dates(d):
            d[c] = pd.to_datetime(d[c], errors="coerce", format="mixed")
            log.append(f"Parsed **{c}** as a date")
    if fixes.get("text"):
        for c in d.select_dtypes(include="object").columns:
            if d[c].nunique() <= 200:
                d[c], k = standardize_categories(d[c])
                if k:
                    log.append(f"Standardised {k} inconsistent labels in **{c}**")
    if fixes.get("dupes"):
        k = int(d.duplicated().sum())
        if k:
            d = d.drop_duplicates().reset_index(drop=True)
            log.append(f"Removed {k} duplicate rows")
    if fixes.get("constant"):
        const = [c for c in d.columns if d[c].nunique(dropna=True) <= 1]
        if const:
            d = d.drop(columns=const)
            log.append(f"Dropped constant columns: {', '.join(const)}")
    if fixes.get("invalid"):
        for c in d.select_dtypes(include="number").columns:
            if POSITIVE_HINTS.search(c):
                k = int((d[c] < 0).sum())
                if k:
                    d.loc[d[c] < 0, c] = np.nan
                    log.append(f"Set {k} impossible negative values in **{c}** to missing")
            if re.search(r"\bage\b|_age$|^age", c, re.I):
                k = int((d[c] > 110).sum())
                if k:
                    d.loc[d[c] > 110, c] = np.nan
                    log.append(f"Set {k} impossible ages (>110) in **{c}** to missing")
    mv = fixes.get("missing", "Keep as is")
    if mv == "Drop rows with any missing":
        k = len(d)
        d = d.dropna().reset_index(drop=True)
        log.append(f"Dropped {k - len(d)} rows containing missing values")
    elif mv == "Impute (median / mode)":
        for c in d.columns:
            k = int(d[c].isna().sum())
            if not k:
                continue
            if pd.api.types.is_numeric_dtype(d[c]):
                d[c] = d[c].fillna(d[c].median())
            elif not d[c].mode().empty:
                d[c] = d[c].fillna(d[c].mode().iloc[0])
            log.append(f"Imputed {k} missing values in **{c}**")
    return d, log


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def variable_table(df: pd.DataFrame, roles: dict) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        row = {
            "Variable": c,
            "Pandas dtype": str(s.dtype),
            "Role": roles[c],
            "Non-null": int(s.notna().sum()),
            "Missing %": round(s.isna().mean() * 100, 2),
            "Unique": int(s.nunique()),
            "Example values": ", ".join(map(str, nn.unique()[:3])),
        }
        if pd.api.types.is_numeric_dtype(s) and len(nn):
            row.update({"Min": nn.min(), "Mean": round(nn.mean(), 3), "Max": nn.max()})
        elif pd.api.types.is_datetime64_any_dtype(s) and len(nn):
            row.update({"Min": str(nn.min().date()), "Mean": "", "Max": str(nn.max().date())})
        else:
            top = nn.value_counts()
            row.update({"Min": "", "Mean": f"top: {top.index[0]}" if len(top) else "", "Max": ""})
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("Min", "Mean", "Max"):
        out[c] = out[c].astype(str)
    return out


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame()
    d = df[cols]
    out = d.describe().T
    out["median"] = d.median()
    out["IQR"] = d.quantile(0.75) - d.quantile(0.25)
    out["skew"] = d.skew()
    out["kurtosis"] = d.kurtosis()
    out["CV %"] = (d.std() / d.mean().replace(0, np.nan) * 100)
    out["missing"] = d.isna().sum()
    return out.round(3)


def skew_label(sk: float) -> str:
    if abs(sk) < 0.5:
        return "approximately symmetric"
    side = "right (positively)" if sk > 0 else "left (negatively)"
    level = "moderately" if abs(sk) < 1 else "highly"
    return f"{level} skewed to the {side}"


# --------------------------------------------------------------------------- #
# Outliers / anomalies
# --------------------------------------------------------------------------- #
def outlier_mask(s: pd.Series, method: str, k: float) -> tuple[pd.Series, float, float]:
    x = s.astype(float)
    if method == "IQR":
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
    elif method == "Z-score":
        mu, sd = x.mean(), x.std()
        lo, hi = mu - k * sd, mu + k * sd
    else:  # Modified Z (MAD)
        med = x.median()
        mad = (x - med).abs().median()
        scale = 1.4826 * mad if mad > 0 else x.std()
        lo, hi = med - k * scale, med + k * scale
    return (x < lo) | (x > hi), lo, hi


def outlier_table(df, cols, method, k) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.nunique() < 3:
            continue
        m, lo, hi = outlier_mask(s, method, k)
        rows.append({"Variable": c, "Outliers": int(m.sum()), "Outlier %": round(m.mean() * 100, 2),
                     "Lower bound": round(lo, 3), "Upper bound": round(hi, 3),
                     "Min": s.min(), "Max": s.max()})
    return pd.DataFrame(rows).sort_values("Outlier %", ascending=False) if rows else pd.DataFrame()


def mahalanobis(df: pd.DataFrame, cols: list[str], q: float = 0.999):
    d = df[cols].dropna()
    z = (d - d.mean()) / d.std(ddof=0).replace(0, 1)
    inv = np.linalg.pinv(np.cov(z.values, rowvar=False))
    md2 = np.einsum("ij,jk,ik->i", z.values, inv, z.values)
    thr = stats.chi2.ppf(q, df=len(cols))
    return pd.Series(md2, index=d.index), thr


# --------------------------------------------------------------------------- #
# Hypothesis tests
# --------------------------------------------------------------------------- #
def fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


def normality(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    res = {}
    if len(x) >= 3:
        xs = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
        res["Shapiro-Wilk"] = stats.shapiro(xs).pvalue
    if len(x) >= 20:
        res["D'Agostino K²"] = stats.normaltest(x).pvalue
    if len(x) >= 5:
        res["Kolmogorov-Smirnov"] = stats.kstest((x - x.mean()) / (x.std(ddof=1) or 1), "norm").pvalue
    return res


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else 0.0


def effect_label(v, kind):
    cuts = {"d": (0.2, 0.5, 0.8), "eta": (0.01, 0.06, 0.14), "v": (0.1, 0.3, 0.5), "r": (0.1, 0.3, 0.5)}[kind]
    v = abs(v)
    return "negligible" if v < cuts[0] else "small" if v < cuts[1] else "medium" if v < cuts[2] else "large"


def compare_groups(df, num, grp, groups, alpha):
    d = df[[num, grp]].dropna()
    samples = {g: d.loc[d[grp] == g, num].astype(float).values for g in groups}
    samples = {g: v for g, v in samples.items() if len(v) >= 3}
    k = len(samples)
    if k < 2:
        return None
    vals = list(samples.values())
    norm_p = {str(g): normality(v).get("Shapiro-Wilk", np.nan) for g, v in samples.items()}
    all_normal = all((p > alpha) for p in norm_p.values())
    large = all(len(v) >= 30 for v in vals)
    lev_p = stats.levene(*vals, center="median").pvalue
    equal_var = lev_p > alpha
    parametric = all_normal or large
    tests = []
    if k == 2:
        a, b = vals
        t_eq = stats.ttest_ind(a, b, equal_var=True)
        t_w = stats.ttest_ind(a, b, equal_var=False)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        rec = ("Student's t-test" if equal_var else "Welch's t-test") if parametric else "Mann-Whitney U"
        tests = [("Student's t-test", t_eq.statistic, t_eq.pvalue),
                 ("Welch's t-test", t_w.statistic, t_w.pvalue),
                 ("Mann-Whitney U", mw.statistic, mw.pvalue)]
        d_ = cohens_d(a, b)
        effect = ("Cohen's d", d_, effect_label(d_, "d"))
    else:
        an = stats.f_oneway(*vals)
        kw = stats.kruskal(*vals)
        tests = [("One-way ANOVA", an.statistic, an.pvalue), ("Kruskal-Wallis H", kw.statistic, kw.pvalue)]
        try:
            ag = stats.alexandergovern(*vals)
            tests.insert(1, ("Welch/Alexander-Govern", ag.statistic, ag.pvalue))
        except Exception:
            ag = None
        if parametric:
            rec = "One-way ANOVA" if equal_var or ag is None else "Welch/Alexander-Govern"
        else:
            rec = "Kruskal-Wallis H"
        allv = np.concatenate(vals)
        ss_b = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in vals)
        ss_t = ((allv - allv.mean()) ** 2).sum()
        eta = ss_b / ss_t if ss_t > 0 else 0
        effect = ("Eta squared η²", eta, effect_label(eta, "eta"))
    tbl = pd.DataFrame(tests, columns=["Test", "Statistic", "p-value"])
    tbl["Recommended"] = tbl["Test"].eq(rec).map({True: "✅", False: ""})
    rec_p = float(tbl.loc[tbl["Test"] == rec, "p-value"].iloc[0])
    # post-hoc pairwise
    posthoc = None
    if k > 2 and rec_p < alpha:
        pairs = list(combinations(samples.keys(), 2))
        rows = []
        for g1, g2 in pairs:
            a, b = samples[g1], samples[g2]
            p = (stats.ttest_ind(a, b, equal_var=equal_var).pvalue if parametric
                 else stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            padj = min(p * len(pairs), 1.0)
            rows.append({"Group A": g1, "Group B": g2, "Mean A": a.mean(), "Mean B": b.mean(),
                         "p (Bonferroni)": padj, "Significant": "Yes" if padj < alpha else "No"})
        posthoc = pd.DataFrame(rows).sort_values("p (Bonferroni)")
    summary = pd.DataFrame({
        "Group": [str(g) for g in samples], "n": [len(v) for v in vals],
        "Mean": [v.mean() for v in vals], "Median": [np.median(v) for v in vals],
        "Std": [v.std(ddof=1) for v in vals], "Shapiro p": [norm_p[str(g)] for g in samples]})
    return dict(tests=tbl, rec=rec, rec_p=rec_p, effect=effect, levene=lev_p, all_normal=all_normal,
                large=large, parametric=parametric, equal_var=equal_var, summary=summary, posthoc=posthoc, k=k)


def chi_square(df, a, b, max_levels=20):
    d = df[[a, b]].dropna()
    for c in (a, b):
        top = d[c].value_counts().index[:max_levels]
        d = d[d[c].isin(top)]
    ct = pd.crosstab(d[a], d[b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    low_exp = (exp < 5).mean() * 100
    fisher_p = None
    if ct.shape == (2, 2):
        fisher_p = stats.fisher_exact(ct.values).pvalue
    resid = (ct - exp) / np.sqrt(exp)
    return dict(ct=ct, chi2=chi2, p=p, dof=dof, v=v, low_exp=low_exp, fisher_p=fisher_p,
                resid=pd.DataFrame(resid, index=ct.index, columns=ct.columns), n=n)


def correlation_test(df, x, y):
    d = df[[x, y]].dropna().astype(float)
    if len(d) < 5:
        return None
    pr = stats.pearsonr(d[x], d[y])
    sr = stats.spearmanr(d[x], d[y])
    kt = stats.kendalltau(d[x], d[y]) if len(d) <= 5000 else None
    rows = [("Pearson r (linear)", pr.statistic, pr.pvalue), ("Spearman ρ (monotonic)", sr.statistic, sr.pvalue)]
    if kt is not None:
        rows.append(("Kendall τ (rank)", kt.statistic, kt.pvalue))
    return dict(table=pd.DataFrame(rows, columns=["Coefficient", "Value", "p-value"]),
                pearson=pr.statistic, spearman=sr.statistic, p=pr.pvalue, sp=sr.pvalue, n=len(d))


# --------------------------------------------------------------------------- #
# Correlations
# --------------------------------------------------------------------------- #
def top_pairs(corr: pd.DataFrame, n=10) -> pd.DataFrame:
    rows = []
    cols = corr.columns
    for i, j in combinations(range(len(cols)), 2):
        v = corr.iloc[i, j]
        if not np.isnan(v):
            rows.append({"Variable A": cols[i], "Variable B": cols[j], "r": round(v, 3),
                         "|r|": abs(v), "Strength": effect_label(v, "r")})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("|r|", ascending=False).drop(columns="|r|").head(n)


# --------------------------------------------------------------------------- #
# Data-quality issues
# --------------------------------------------------------------------------- #
def find_issues(df: pd.DataFrame, roles: dict, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    issues = []
    n = len(df)

    def add(sev, cat, col, detail, rec):
        issues.append({"Severity": sev, "Issue": cat, "Column": col, "Details": detail, "Recommendation": rec})

    if n == 0:
        add("High", "Empty dataset", "—", "No rows remain", "Relax filters or check the file")
        return pd.DataFrame(issues)

    # Missing values
    for c in df.columns:
        pct = df[c].isna().mean() * 100
        if pct > 0:
            sev = "High" if pct > 30 else "Medium" if pct > 5 else "Low"
            rec = ("Consider dropping the column or using model-based imputation" if pct > 30
                   else "Impute (median for numeric / mode for categorical) or investigate the cause")
            add(sev, "Missing values", c, f"{df[c].isna().sum()} missing ({pct:.1f}%)", rec)
    # Duplicates
    dup = int(df.duplicated().sum())
    if dup:
        add("High" if dup / n > 0.05 else "Medium", "Duplicate rows", "(all)",
            f"{dup} fully duplicated rows ({dup / n * 100:.1f}%)", "Remove duplicates unless repeated records are valid")
    # ID columns with duplicates
    for c, r in roles.items():
        if (r == "ID / Free text" or re.search(r"(^id$|_id$|id_|^id)", c, re.I)) and df[c].nunique() > 0.8 * n:
            k = int(df[c].dropna().duplicated().sum())
            if k:
                add("Medium", "Duplicate identifiers", c, f"{k} repeated IDs in an identifier-like column",
                    "Check whether IDs should be unique; deduplicate on this key")
    # Constant / near-constant
    for c in df.columns:
        vc = df[c].value_counts(normalize=True, dropna=True)
        if len(vc) <= 1:
            add("Medium", "Constant column", c, "Only one distinct value — carries no information", "Drop this column")
        elif vc.iloc[0] > 0.95:
            add("Low", "Near-constant column", c, f"'{vc.index[0]}' makes up {vc.iloc[0] * 100:.1f}% of values",
                "Low variance — consider dropping or grouping")
    # Inconsistent categories
    for c in df.select_dtypes(include="object").columns:
        nn = df[c].dropna().astype(str)
        if nn.nunique() > 200 or nn.empty:
            continue
        key = nn.str.strip().str.lower()
        variants = nn.groupby(key).unique()
        bad = variants[variants.apply(len) > 1]
        if len(bad):
            ex = "; ".join(" / ".join(repr(v) for v in vs[:3]) for vs in bad.values[:3])
            add("Medium", "Inconsistent labels", c, f"{len(bad)} values with case/whitespace variants: {ex}",
                "Trim whitespace and standardise case (Quick fix: 'Standardise text labels')")
    # Type issues
    for c in detect_text_numbers(df):
        add("Medium", "Numbers stored as text", c, "≥90% of values parse as numbers", "Convert to a numeric dtype")
    for c in detect_text_dates(df):
        add("Low", "Dates stored as text", c, "Values parse as dates", "Convert to datetime to unlock time analysis")
    # Impossible / suspicious values
    for c in df.select_dtypes(include="number").columns:
        s = df[c].dropna()
        if s.empty:
            continue
        neg = int((s < 0).sum())
        if neg and (POSITIVE_HINTS.search(c) or (s >= 0).mean() > 0.99):
            add("High", "Impossible negative values", c, f"{neg} negative values (min = {s.min():g})",
                "Treat as data-entry errors: set to missing or correct at source")
        if re.search(r"\bage\b|_age$|^age", c, re.I) and (s > 110).any():
            add("High", "Out-of-range values", c, f"{int((s > 110).sum())} ages above 110 (max = {s.max():g})",
                "Validate against a plausible range")
    # Future dates
    now = pd.Timestamp.now()
    for c in df.select_dtypes(include="datetime").columns:
        k = int((df[c] > now).sum())
        if k:
            add("Medium", "Future dates", c, f"{k} dates after today", "Check for typos in the year")
    # Extreme outliers & skew
    for c, r in roles.items():
        if r != "Numeric":
            continue
        s = df[c].dropna()
        if len(s) < 10:
            continue
        m, lo, hi = outlier_mask(s, "IQR", 3.0)
        if m.sum():
            add("Medium" if m.mean() > 0.01 else "Low", "Extreme outliers", c,
                f"{int(m.sum())} values beyond 3×IQR (outside {lo:.2f} … {hi:.2f})",
                "Verify whether these are errors or genuine extremes; consider capping or robust methods")
        sk = s.skew()
        if abs(sk) > 1:
            add("Low", "Highly skewed distribution", c, f"Skewness = {sk:.2f}",
                "Use median/IQR, non-parametric tests, or a log / Box-Cox transform")
    # Multicollinearity
    num = [c for c, r in roles.items() if r.startswith("Numeric")]
    if len(num) >= 2:
        corr = df[num].corr()
        for i, j in combinations(range(len(num)), 2):
            v = corr.iloc[i, j]
            if abs(v) > 0.9:
                add("Medium", "Multicollinearity", f"{num[i]} ↔ {num[j]}", f"Pearson r = {v:.2f}",
                    "Keep one of the pair or combine them before modelling")
    # Imbalance
    for c, r in roles.items():
        if r == "Binary":
            vc = df[c].value_counts(normalize=True)
            if vc.iloc[-1] < 0.1:
                add("Low", "Class imbalance", c, f"Minority class '{vc.index[-1]}' = {vc.iloc[-1] * 100:.1f}%",
                    "If used as a target, use stratified splits, class weights or resampling")
    # High cardinality
    for c, r in roles.items():
        if r == "High-cardinality text":
            add("Low", "High cardinality", c, f"{df[c].nunique()} distinct values",
                "Group rare levels into 'Other' or use target/frequency encoding")
    order = {"High": 0, "Medium": 1, "Low": 2}
    out = pd.DataFrame(issues)
    if not out.empty:
        out = out.sort_values("Severity", key=lambda s: s.map(order)).reset_index(drop=True)
    return out


def health_score(issues: pd.DataFrame) -> int:
    if issues.empty:
        return 100
    pen = issues["Severity"].map({"High": 8, "Medium": 4, "Low": 1.5}).sum()
    return int(max(0, round(100 - pen)))


def missingness_dependence(df, num_cols, max_cols=6):
    """Is missingness in column X related to the values of other numeric columns?
    (A quick MCAR check: Mann-Whitney between rows where X is missing vs present.)"""
    rows = []
    miss_cols = [c for c in df.columns if 0 < df[c].isna().mean() < 0.95][:max_cols]
    for mc in miss_cols:
        flag = df[mc].isna()
        for nc in num_cols:
            if nc == mc:
                continue
            a = df.loc[flag, nc].dropna()
            b = df.loc[~flag, nc].dropna()
            if len(a) >= 5 and len(b) >= 5:
                p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
                rows.append({"Missing in": mc, "Compared on": nc, "Mean when missing": a.mean(),
                             "Mean when present": b.mean(), "p-value": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p (Bonferroni)"] = (out["p-value"] * len(out)).clip(upper=1)
        out = out.sort_values("p-value")
    return out


# --------------------------------------------------------------------------- #
# Questions & insights
# --------------------------------------------------------------------------- #
def generate_questions(df, roles, L, target=None) -> list[tuple[str, str, str]]:
    """Return (theme, question, where to answer it)."""
    q = []
    q.append(("Structure", f"What does each of the {len(df):,} rows represent, and which of the "
              f"{df.shape[1]} variables are identifiers, measures, or categories?", "🧬 Structure"))
    q.append(("Quality", "Which variables have missing values — is the missingness random or does it "
              "depend on other variables?", "🩺 Data Issues"))
    q.append(("Quality", "Are there duplicate records, impossible values, or inconsistent labels that "
              "would bias results?", "🩺 Data Issues"))
    num, cat, dates = L["num"], L["group"], L["dates"]
    tgt = target if target in df.columns else (num[0] if num else None)
    if tgt is not None and tgt in num:
        others = [c for c in num if c != tgt]
        q.append(("Drivers", f"Which numeric variables are most strongly associated with **{tgt}**?", "📈 Trends & Patterns"))
        for c in cat[:3]:
            if c != tgt:
                q.append(("Hypothesis", f"Does the average **{tgt}** differ significantly across **{c}**?", "🧪 Hypothesis Tests"))
        if others:
            q.append(("Hypothesis", f"Is **{tgt}** significantly correlated with **{others[0]}**?", "🧪 Hypothesis Tests"))
    elif tgt is not None and tgt in cat:
        for c in [c for c in cat if c != tgt][:2]:
            q.append(("Hypothesis", f"Is **{tgt}** associated with **{c}** (chi-square test)?", "🧪 Hypothesis Tests"))
        for c in num[:2]:
            q.append(("Hypothesis", f"Does **{c}** differ between **{tgt}** groups?", "🧪 Hypothesis Tests"))
    if dates and num:
        q.append(("Trend", f"How does **{tgt or num[0]}** change over **{dates[0]}** — is there a trend or seasonality?",
                  "📈 Trends & Patterns"))
    if num:
        q.append(("Distribution", f"Is **{num[0]}** normally distributed, or skewed (which affects test choice)?",
                  "📊 Distributions"))
        q.append(("Anomaly", "Which records are outliers, and are they errors or genuine extreme cases?", "🚨 Anomalies"))
    if len(cat) >= 2:
        q.append(("Pattern", f"Is there a relationship between **{cat[0]}** and **{cat[1]}**?", "🧪 Hypothesis Tests"))
    return q


def auto_insights(df, roles, L, target=None) -> list[str]:
    ins = []
    num, grp, dates = L["num"], L["group"], L["dates"]
    if len(L["num_all"]) >= 2:
        tp = top_pairs(df[L["num_all"]].corr(numeric_only=True), 1)
        if not tp.empty:
            r = tp.iloc[0]
            ins.append(f"🔗 Strongest correlation: **{r['Variable A']}** & **{r['Variable B']}** (r = {r['r']:.2f}, {r['Strength']}).")
    if num:
        sk = df[num].skew().dropna()
        if len(sk):
            c = sk.abs().idxmax()
            ins.append(f"📐 Most skewed variable: **{c}** (skew = {sk[c]:.2f}, {skew_label(sk[c])}).")
    miss = df.isna().mean()
    if miss.max() > 0:
        ins.append(f"🕳️ Most incomplete variable: **{miss.idxmax()}** ({miss.max() * 100:.1f}% missing). "
                   f"Overall {df.isna().sum().sum():,} missing cells.")
    dup = int(df.duplicated().sum())
    if dup:
        ins.append(f"🧬 **{dup}** duplicate rows found ({dup / len(df) * 100:.1f}%).")
    if grp:
        c = grp[0]
        vc = df[c].value_counts(normalize=True)
        if len(vc):
            ins.append(f"🏷️ In **{c}**, the most common value is **{vc.index[0]}** ({vc.iloc[0] * 100:.1f}%).")
    if dates:
        dc = dates[0]
        s = df[dc].dropna()
        if len(s):
            ins.append(f"📅 **{dc}** spans {s.min().date()} → {s.max().date()} ({(s.max() - s.min()).days} days).")
            if target in num or num:
                t = target if target in num else num[0]
                m = df.set_index(dc)[t].resample("MS").sum()
                if len(m) >= 3:
                    best = m.idxmax()
                    ins.append(f"📈 Peak month for total **{t}**: **{best.strftime('%b %Y')}**.")
    if target in num and grp:
        best = None
        for g in grp:
            if g == target:
                continue
            means = df.groupby(g)[target].mean()
            if len(means) >= 2 and means.min() != 0:
                ratio = means.max() / means.min() if means.min() > 0 else np.nan
                if best is None or (not np.isnan(ratio) and ratio > best[1]):
                    best = (g, ratio, means.idxmax(), means.idxmin())
        if best and not np.isnan(best[1]):
            ins.append(f"🎯 **{best[0]}** shows the biggest gap in mean **{target}**: "
                       f"'{best[2]}' is {best[1]:.1f}× '{best[3]}'.")
    return ins
