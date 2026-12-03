"""Generate a realistic sample dataset (retail orders) with deliberately planted
data-quality issues so every EDA feature has something to find."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1200

dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
category = rng.choice(["Electronics", "Clothing", "Home", "Sports", "Books"], n,
                      p=[0.25, 0.25, 0.2, 0.15, 0.15])
base_price = {"Electronics": 450, "Clothing": 60, "Home": 120, "Sports": 90, "Books": 25}
unit_price = np.array([rng.lognormal(np.log(base_price[c]), 0.35) for c in category]).round(2)
quantity = rng.poisson(2.2, n) + 1
discount = rng.choice([0, 0.05, 0.1, 0.15, 0.2, 0.3], n, p=[0.35, 0.2, 0.2, 0.1, 0.1, 0.05])
# seasonality: Q4 boost
month = dates.month
season = np.where(month >= 10, 1.25, 1.0)
revenue = (unit_price * quantity * (1 - discount) * season).round(2)
age = rng.normal(38, 12, n).clip(18, 80).round()
gender = rng.choice(["Male", "Female", "Other"], n, p=[0.48, 0.48, 0.04])
payment = rng.choice(["Card", "UPI", "Cash", "Wallet"], n, p=[0.35, 0.4, 0.15, 0.1])
delivery_days = (rng.gamma(2.0, 1.6, n) + np.where(region == "West", 1.5, 0)).round(1)
# rating depends on delivery time
rating = (5 - 0.25 * delivery_days + rng.normal(0, 0.7, n)).clip(1, 5).round()
returned = (rng.random(n) < (0.05 + 0.04 * (rating <= 2) + 0.03 * (category == "Clothing"))).astype(int)

df = pd.DataFrame({
    "order_id": [f"ORD{100000 + i}" for i in range(n)],
    "order_date": dates.strftime("%Y-%m-%d"),
    "region": region,
    "category": category,
    "customer_age": age,
    "gender": gender,
    "payment_method": payment,
    "unit_price": unit_price,
    "quantity": quantity,
    "discount": discount,
    "revenue": revenue,
    "delivery_days": delivery_days,
    "rating": rating,
    "returned": returned,
    "store_country": "India",                      # constant column
})

# ---- planted issues ----
idx = rng.choice(n, 60, replace=False); df.loc[idx[:40], "customer_age"] = np.nan
df.loc[idx[40:], "rating"] = np.nan
df.loc[rng.choice(n, 25, replace=False), "payment_method"] = np.nan
df.loc[rng.choice(n, 15, replace=False), "region"] = "north "      # inconsistent casing/whitespace
df.loc[rng.choice(n, 8, replace=False), "region"] = "EAST"
df.loc[rng.choice(n, 6, replace=False), "revenue"] *= 25           # extreme outliers
df.loc[rng.choice(n, 4, replace=False), "quantity"] = -1           # impossible values
df.loc[rng.choice(n, 3, replace=False), "customer_age"] = 150      # impossible age
df = pd.concat([df, df.sample(20, random_state=1)], ignore_index=True)  # duplicates
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("sample_retail_orders.csv", index=False)
print(df.shape)
