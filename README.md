# 🔎 EDA Studio: Interactive Exploratory Data Analysis

Upload any CSV, Excel, JSON or Parquet file and get a complete EDA in your browser.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (tabs, sidebar, charts) |
| `analysis.py` | EDA logic: type inference, cleaning, outliers, statistical tests, issue detection. Uses only pandas and scipy, so you can reuse it in notebooks |
| `make_sample.py` | Builds `sample_retail_orders.csv`, a retail dataset with planted data problems |
| `.streamlit/config.toml` | Theme and server settings |

## How the app maps to the EDA steps
| EDA step | Where |
|---|---|
| Ask meaningful questions | **🏠 Overview**: questions generated from your columns (each links to the tab that answers it), plus your own questions |
| Explore structure, variables and types | **🧬 Structure**: dtype, inferred role, missing %, unique counts, summary statistics |
| Find trends, patterns and anomalies | **📊 Distributions**, **📈 Trends & Patterns** (correlations, time trends and seasonality, scatter, group comparisons, crosstabs), **🚨 Anomalies** (IQR, Z-score, MAD, Mahalanobis, time-series bands) |
| Test hypotheses and check assumptions | **🧪 Hypothesis Tests**: t-test/Welch/Mann-Whitney, ANOVA/Kruskal with post-hoc tests, chi-square/Fisher, Pearson/Spearman, normality tests and transforms, one-sample t-test. Assumptions are checked first, effect sizes are reported, and results are explained in plain language |
| Find data issues | **🩺 Data Issues**: severity-ranked issue log with recommendations, missingness analysis (MCAR check), validation checklist |

The sidebar **Quick fixes** (standardise labels, remove duplicates, drop constant columns, blank out impossible values, impute or drop missing values) update every tab immediately. You can download the cleaned data and a Markdown EDA report from the Overview tab.
