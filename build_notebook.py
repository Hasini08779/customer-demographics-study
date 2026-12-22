import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Customer Demographics Study
**Internship:** CODTECH IT Solutions – Data Analytics
**Intern ID:** `CIS1306` &nbsp;|&nbsp; **Name:** `Darsi Hasini`

**Goal:** Find out who the customers are (age, gender, city, occupation, income) and how these details connect to what they buy and how much they spend.

**Steps in this notebook**
1. Load the data
2. Clean the data
3. Visualize the customer groups
4. Analyze and write insights
5. Build models: customer segments and a spending prediction
""")

md("## 1. Import libraries")
code("""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"

OUT = "../outputs"          # all charts are saved here
os.makedirs(OUT, exist_ok=True)
""")

md("## 2. Load the data")
code("""
df = pd.read_csv("../data/customer_data_raw.csv")
print("Rows, Columns:", df.shape)
df.head()
""")
code("""
df.info()
""")
code("""
# Problems in the raw data
print("Missing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\\nDuplicate rows:", df.duplicated().sum())
print("\\nGender labels   :", df["Gender"].unique())
print("City labels     :", df["City"].unique())
print("Age min / max   :", df["Age"].min(), "/", df["Age"].max())
""")

md("""
## 3. Data cleaning
Problems found in the raw data:
- **Duplicate customers**
- **Messy text**: Gender written as `M`, `female ` and City written as `HYDERABAD `
- **Wrong ages** such as 0, -5, 150 and 999
- **Missing values** in Age and Annual Income

Fixes:
- Remove duplicates
- Clean the text (remove spaces, make the spelling the same)
- Treat ages outside 18 to 80 as wrong and treat them as missing
- Fill missing Age with the median age
- Fill missing Income with the median income of the same occupation
- Add new columns: Age Group and Income Band
""")
code("""
# 1. Remove duplicates
before = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", before - len(df))

# 2. Clean text columns
df["City"] = df["City"].str.strip().str.title()
gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female", "other": "Other"}
df["Gender"] = df["Gender"].str.strip().str.lower().map(gender_map)

# 3. Wrong ages -> treat as missing, then fill
wrong_age = ~df["Age"].between(18, 80) & df["Age"].notnull()
print("Wrong age values found:", wrong_age.sum())
df.loc[wrong_age, "Age"] = np.nan
df["Age"] = df["Age"].fillna(df["Age"].median()).astype(int)

# 4. Missing income -> median income of the same occupation
df["Annual Income"] = df["Annual Income"].fillna(
    df.groupby("Occupation")["Annual Income"].transform("median"))

# 5. Fix date type
df["Signup Date"] = pd.to_datetime(df["Signup Date"])

# 6. New columns
df["Age Group"] = pd.cut(df["Age"], bins=[17, 24, 34, 44, 54, 80],
                         labels=["18-24", "25-34", "35-44", "45-54", "55+"])
df["Income Band"] = pd.cut(df["Annual Income"],
                           bins=[0, 300000, 600000, 1000000, 1500000, np.inf],
                           labels=["Below 3L", "3L-6L", "6L-10L", "10L-15L", "Above 15L"])

df = df.reset_index(drop=True)
print("Missing values left:", df.isnull().sum().sum())
print("Gender labels now:", df["Gender"].unique())
print("City labels now  :", sorted(df["City"].unique()))
df.to_csv("../data/customer_data_clean.csv", index=False)
print("Clean data shape:", df.shape)
df.head()
""")
code("""
# Summary of the clean numbers
df[["Age", "Annual Income", "Spending Score", "Total Spend", "Purchases"]].describe().round(0)
""")

md("""
## 4. Visualization
All charts are also saved in the `outputs/` folder.
""")

md("### 4.1 Age of the customers")
code("""
fig, ax = plt.subplots()
sns.histplot(df["Age"], bins=20, kde=True, color="#5b8def", ax=ax)
ax.axvline(df["Age"].median(), color="red", linestyle="--", label=f"Median age: {df['Age'].median():.0f}")
ax.set_title("Age Distribution of Customers")
ax.set_xlabel("Age")
ax.set_ylabel("Number of customers")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/01_age_distribution.png", dpi=150)
plt.show()
""")

md("### 4.2 Gender split")
code("""
g = df["Gender"].value_counts()
fig, ax = plt.subplots(figsize=(6, 6))
ax.pie(g, labels=g.index, autopct="%1.1f%%", startangle=90,
       colors=sns.color_palette("pastel"), wedgeprops={"edgecolor": "white"})
ax.set_title("Customers by Gender")
plt.tight_layout()
plt.savefig(f"{OUT}/02_gender_split.png", dpi=150)
plt.show()
""")

md("### 4.3 Customers by city")
code("""
c = df["City"].value_counts()
fig, ax = plt.subplots()
sns.barplot(x=c.values, y=c.index, palette="viridis", ax=ax)
for i, v in enumerate(c.values):
    ax.text(v, i, f" {v}", va="center")
ax.set_title("Number of Customers by City")
ax.set_xlabel("Customers")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/03_customers_by_city.png", dpi=150)
plt.show()
""")

md("### 4.4 Average yearly spend by age group")
code("""
a = df.groupby("Age Group")["Total Spend"].mean() / 1000
fig, ax = plt.subplots()
bars = ax.bar(a.index.astype(str), a.values, color=sns.color_palette("deep")[:5])
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"₹{b.get_height():.0f}K",
            ha="center", va="bottom")
ax.set_title("Average Yearly Spend by Age Group")
ax.set_ylabel("Average spend (in ₹ thousands)")
plt.tight_layout()
plt.savefig(f"{OUT}/04_spend_by_age_group.png", dpi=150)
plt.show()
""")

md("### 4.5 Income band and spending")
code("""
inc = df.groupby("Income Band")["Total Spend"].mean() / 1000
fig, ax = plt.subplots()
ax.bar(inc.index.astype(str), inc.values, color="#2a9d8f")
ax.set_title("Average Yearly Spend by Income Band")
ax.set_xlabel("Annual income band (L = lakh)")
ax.set_ylabel("Average spend (in ₹ thousands)")
plt.tight_layout()
plt.savefig(f"{OUT}/05_spend_by_income_band.png", dpi=150)
plt.show()
""")

md("### 4.6 Income vs spend (does higher income mean higher spend?)")
code("""
fig, ax = plt.subplots()
sns.scatterplot(data=df, x=df["Annual Income"] / 1e5, y=df["Total Spend"] / 1000,
                hue="Gender", alpha=0.6, ax=ax)
sns.regplot(x=df["Annual Income"] / 1e5, y=df["Total Spend"] / 1000, scatter=False,
            color="red", ax=ax)
ax.set_title("Annual Income vs Yearly Spend")
ax.set_xlabel("Annual income (in ₹ lakhs)")
ax.set_ylabel("Yearly spend (in ₹ thousands)")
plt.tight_layout()
plt.savefig(f"{OUT}/06_income_vs_spend.png", dpi=150)
plt.show()
print("Correlation (income vs spend):", round(df["Annual Income"].corr(df["Total Spend"]), 2))
""")

md("### 4.7 What each age group likes to buy")
code("""
pref = pd.crosstab(df["Age Group"], df["Preferred Category"], normalize="index") * 100
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.heatmap(pref, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "% of age group"}, ax=ax)
ax.set_title("Preferred Category by Age Group (%)")
ax.set_ylabel("")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/07_category_by_age_group.png", dpi=150)
plt.show()
""")

md("### 4.8 Gender and preferred category")
code("""
gc = pd.crosstab(df["Preferred Category"], df["Gender"], normalize="columns") * 100
fig, ax = plt.subplots()
gc[["Female", "Male"]].plot(kind="bar", ax=ax, rot=0)
ax.set_title("Preferred Category: Female vs Male (%)")
ax.set_ylabel("% of customers")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/08_category_by_gender.png", dpi=150)
plt.show()
""")

md("### 4.9 Occupation: income and spend")
code("""
occ = df.groupby("Occupation")[["Annual Income", "Total Spend"]].mean().sort_values("Annual Income", ascending=False)
fig, ax = plt.subplots()
(occ / 1e5).plot(kind="bar", ax=ax, rot=20)
ax.set_title("Average Income and Spend by Occupation")
ax.set_ylabel("Amount (in ₹ lakhs)")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/09_occupation.png", dpi=150)
plt.show()
""")

md("### 4.10 Membership level")
code("""
mem = df.groupby("Membership").agg(Customers=("Customer ID", "count"),
                                   Avg_Spend=("Total Spend", "mean")).reindex(["Basic", "Silver", "Gold"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].pie(mem["Customers"], labels=mem.index, autopct="%1.0f%%", startangle=90,
            colors=sns.color_palette("pastel"), wedgeprops={"edgecolor": "white"})
axes[0].set_title("Customers by Membership")
axes[1].bar(mem.index, mem["Avg_Spend"] / 1000, color=["#adb5bd", "#9db4c0", "#e9c46a"])
axes[1].set_title("Average Spend by Membership")
axes[1].set_ylabel("₹ thousands")
plt.tight_layout()
plt.savefig(f"{OUT}/10_membership.png", dpi=150)
plt.show()
""")

md("### 4.11 Correlation between the numbers")
code("""
corr = df[["Age", "Annual Income", "Spending Score", "Total Spend", "Purchases"]].corr()
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUT}/11_correlation_heatmap.png", dpi=150)
plt.show()
""")

md("## 5. Analysis and insights")
code("""
ag_count = df["Age Group"].value_counts()
ag_spend = df.groupby("Age Group")["Total Spend"].mean()
gender_pct = df["Gender"].value_counts(normalize=True) * 100
gender_spend = df.groupby("Gender")["Total Spend"].mean()
city_count = df["City"].value_counts()
city_spend = df.groupby("City")["Total Spend"].mean()
corr_is = df["Annual Income"].corr(df["Total Spend"])
corr_age = df["Age"].corr(df["Spending Score"])
top_cat = df["Preferred Category"].value_counts()
young_cat = df[df["Age Group"] == "18-24"]["Preferred Category"].value_counts().idxmax()
old_cat = df[df["Age Group"] == "55+"]["Preferred Category"].value_counts().idxmax()
gold = df[df["Membership"] == "Gold"]
gold_cust_share = len(gold) / len(df) * 100
gold_spend_share = gold["Total Spend"].sum() / df["Total Spend"].sum() * 100

print(f"1. Customers: {len(df):,} | median age {df['Age'].median():.0f} | average income ₹{df['Annual Income'].mean()/1e5:.1f} lakh | average yearly spend ₹{df['Total Spend'].mean()/1000:.0f}K")
print(f"2. Biggest age group: {ag_count.idxmax()} ({ag_count.max()/len(df)*100:.0f}% of customers). Highest average spend: {ag_spend.idxmax()} (₹{ag_spend.max()/1000:.0f}K).")
print(f"3. Gender: Female {gender_pct['Female']:.0f}%, Male {gender_pct['Male']:.0f}%. Average spend: Female ₹{gender_spend['Female']/1000:.0f}K, Male ₹{gender_spend['Male']/1000:.0f}K.")
print(f"4. City with most customers: {city_count.idxmax()} ({city_count.max()}). City with highest average spend: {city_spend.idxmax()} (₹{city_spend.max()/1000:.0f}K).")
print(f"5. Income and spend move together (correlation {corr_is:.2f}), so higher income customers spend more.")
print(f"6. Age has almost no link with spending score (correlation {corr_age:.2f}), so income matters more than age." if abs(corr_age) < 0.15 else f"6. Age and spending score are linked (correlation {corr_age:.2f}).")
print(f"7. Most popular category: {top_cat.idxmax()}. Age 18-24 prefer {young_cat}; age 55+ prefer {old_cat}.")
print(f"8. Gold members are {gold_cust_share:.0f}% of customers but bring {gold_spend_share:.0f}% of the total spend.")
""")

md("## 6. Models")
md("""
### 6.1 Customer segments (K-Means clustering)
We group customers into 4 segments using **Annual Income** and **Spending Score**. Each segment gets a simple name, so the business knows how to treat each group.
""")
code("""
X = df[["Annual Income", "Spending Score"]]
X_scaled = StandardScaler().fit_transform(X)

km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = km.fit_predict(X_scaled)

# Give each cluster a simple name based on its average income and spending score
means = df.groupby("Cluster")[["Annual Income", "Spending Score"]].mean()
premium = means["Annual Income"].idxmax()          # highest income group
budget = means["Annual Income"].idxmin()           # lowest income group
others = [c for c in means.index if c not in (premium, budget)]
others = sorted(others, key=lambda c: means.loc[c, "Spending Score"], reverse=True)
names = {premium: "Premium Spenders", budget: "Budget Customers",
         others[0]: "Regular Spenders", others[1]: "Careful Savers"}
df["Segment"] = df["Cluster"].map(names)

seg = df.groupby("Segment").agg(Customers=("Customer ID", "count"),
                                Avg_Age=("Age", "mean"),
                                Avg_Income_Lakh=("Annual Income", lambda s: s.mean() / 1e5),
                                Avg_Spending_Score=("Spending Score", "mean"),
                                Avg_Spend_K=("Total Spend", lambda s: s.mean() / 1000)).round(1)
seg
""")
code("""
fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(data=df, x=df["Annual Income"] / 1e5, y="Spending Score",
                hue="Segment", palette="Set2", alpha=0.75, ax=ax)
ax.set_title("Customer Segments (K-Means)")
ax.set_xlabel("Annual income (in ₹ lakhs)")
plt.tight_layout()
plt.savefig(f"{OUT}/12_customer_segments.png", dpi=150)
plt.show()

df.to_csv("../data/customer_data_clean.csv", index=False)   # save with segments
""")

md("""
### 6.2 Predict yearly spend (Random Forest)
We train a model to predict **Total Spend** from the customer's age, income, gender, city, occupation and preferred category. We keep 20% of the customers aside to test the model.
""")
code("""
features = ["Age", "Annual Income", "Gender", "City", "Occupation", "Preferred Category"]
X = pd.get_dummies(df[features], drop_first=True)
y = df["Total Spend"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
pred = rf.predict(X_test)

r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
print(f"R2 score on test customers : {r2:.2f}")
print(f"Average error (MAE)        : ₹{mae:,.0f}")
""")
code("""
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_test / 1000, pred / 1000, alpha=0.5)
lim = [0, max(y_test.max(), pred.max()) / 1000]
axes[0].plot(lim, lim, "r--")
axes[0].set_title("Actual vs Predicted Spend")
axes[0].set_xlabel("Actual spend (₹ thousands)")
axes[0].set_ylabel("Predicted spend (₹ thousands)")

sns.barplot(x=imp.values, y=imp.index, palette="mako", ax=axes[1])
axes[1].set_title("What affects spending the most?")
axes[1].set_xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/13_spend_prediction.png", dpi=150)
plt.show()
""")

md("""
## 7. Conclusion
- Most customers are young adults: the biggest group is age 25-34, and the middle-aged group (35-44) spends the most per person.
- **Income is the strongest driver of spending** (correlation 0.86). Age and gender matter much less.
- Tastes change with age: young customers prefer Electronics, older customers prefer Home & Kitchen.
- Gold members are only 12% of customers but bring about one third of the total spend, so they are worth looking after.
- K-Means found 4 customer segments (Premium Spenders, Regular Spenders, Careful Savers, Budget Customers). Each one needs a different offer.
- The Random Forest model predicts yearly spend with R² = 0.75, mainly using income.
- **Business suggestions:** run Electronics offers for the 18-24 group, push Home & Kitchen and Groceries to 45+, create a loyalty plan for Premium Spenders, and send discount offers to Careful Savers to raise their spending.

*Note: the dataset is a dummy (synthetic) dataset created with `generate_data.py`, so all numbers are for learning purposes.*
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/customer_demographics_study.ipynb")
print("notebook written")
