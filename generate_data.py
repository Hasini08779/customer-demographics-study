"""
generate_data.py
Creates a dummy (synthetic) customer dataset for the Customer Demographics Study.
It also adds a few deliberate data problems (duplicates, missing values,
wrong age values, messy text) so that the data cleaning step is real.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
N = 2000

# ---- Basic details ------------------------------------------------------
cities = ["Hyderabad", "Bengaluru", "Visakhapatnam", "Vijayawada", "Chennai", "Mumbai", "Delhi"]
city_p = [0.24, 0.18, 0.14, 0.12, 0.13, 0.10, 0.09]

age = np.clip(rng.normal(34, 11, N), 18, 70).round().astype(int)
gender = rng.choice(["Female", "Male", "Other"], N, p=[0.52, 0.46, 0.02])
city = rng.choice(cities, N, p=city_p)

# ---- Occupation depends on age -----------------------------------------
def pick_occupation(a):
    if a < 24:
        return rng.choice(["Student", "Salaried", "Self-employed"], p=[0.60, 0.30, 0.10])
    if a < 36:
        return rng.choice(["Salaried", "Self-employed", "Business", "Homemaker", "Student"],
                          p=[0.60, 0.15, 0.10, 0.10, 0.05])
    if a < 56:
        return rng.choice(["Salaried", "Business", "Self-employed", "Homemaker"],
                          p=[0.45, 0.20, 0.15, 0.20])
    return rng.choice(["Retired", "Business", "Salaried", "Homemaker"],
                      p=[0.50, 0.20, 0.15, 0.15])

occupation = np.array([pick_occupation(a) for a in age])

# ---- Annual income (in rupees) -----------------------------------------
base_income = {"Student": 120000, "Salaried": 600000, "Self-employed": 700000,
               "Business": 1200000, "Homemaker": 300000, "Retired": 400000}
income = np.array([base_income[o] for o in occupation], dtype=float)
income *= np.where(occupation == "Salaried", 1 + 0.015 * (age - 25), 1.0)
income *= rng.lognormal(0, 0.30, N)
income = np.clip(income, 50000, 4000000).round(-2)

# ---- Spending score (1-100) and total yearly spend -----------------------
z_inc = (np.log(income) - np.log(income).mean()) / np.log(income).std()
score = 50 + 12 * z_inc - 0.35 * (age - 35) + rng.normal(0, 15, N)
score = np.clip(score, 1, 100).round().astype(int)
spend = income * 0.08 * (score / 50) * rng.lognormal(0, 0.20, N)
spend = np.clip(spend, 1000, None).round(-1)
purchases = rng.poisson(score / 10 + 2) + 1

# ---- Preferred category depends on age and gender ----------------------
cats = ["Electronics", "Fashion", "Groceries", "Home & Kitchen", "Health & Beauty"]
def pick_cat(a, g):
    if a < 28:
        w = [0.38, 0.30, 0.12, 0.05, 0.15]
    elif a < 45:
        w = [0.25, 0.20, 0.22, 0.18, 0.15]
    else:
        w = [0.10, 0.10, 0.30, 0.30, 0.20]
    w = np.array(w)
    if g == "Female":
        w = w * np.array([0.8, 1.5, 1.0, 1.1, 1.4])
    elif g == "Male":
        w = w * np.array([1.4, 0.7, 1.0, 0.9, 0.7])
    return rng.choice(cats, p=w / w.sum())

category = [pick_cat(a, g) for a, g in zip(age, gender)]

# ---- Membership depends on spend ---------------------------------------
q1, q2 = np.quantile(spend, [0.60, 0.88])
membership = np.where(spend >= q2, "Gold", np.where(spend >= q1, "Silver", "Basic"))

signup = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 365 * 5, N), unit="D")

df = pd.DataFrame({
    "Customer ID": [f"CUST-{1000 + i}" for i in range(N)],
    "Age": age, "Gender": gender, "City": city, "Occupation": occupation,
    "Annual Income": income, "Spending Score": score, "Total Spend": spend,
    "Purchases": purchases, "Preferred Category": category,
    "Membership": membership, "Signup Date": signup.strftime("%Y-%m-%d"),
})

# ---- Deliberate dirty data ---------------------------------------------
df = pd.concat([df, df.sample(frac=0.015, random_state=3)], ignore_index=True)   # duplicates
df["Age"] = df["Age"].astype(float)
df.loc[df.sample(frac=0.012, random_state=4).index, "Age"] = np.nan              # missing age
df.loc[df.sample(8, random_state=5).index, "Age"] = [150, 0, -5, 999, 120, 200, 3, 101]  # wrong ages
df.loc[df.sample(frac=0.025, random_state=6).index, "Annual Income"] = np.nan    # missing income
g_idx = df.sample(frac=0.12, random_state=8).index
df.loc[g_idx, "Gender"] = df.loc[g_idx, "Gender"].map({"Male": "M", "Female": "female ", "Other": "Other"})
c_idx = df.sample(frac=0.10, random_state=9).index
df.loc[c_idx, "City"] = df.loc[c_idx, "City"].str.upper() + " "                  # messy city text
df = df.sample(frac=1, random_state=11).reset_index(drop=True)

df.to_csv("data/customer_data_raw.csv", index=False)
print("Raw dataset saved:", df.shape)
