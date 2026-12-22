"""
Customer Demographics Dashboard (Streamlit)
Run from the main project folder with:
    python3 -m streamlit run dashboard/app.py
Shows who the customers are, with filters for city, gender and age group.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Customer Demographics Dashboard", layout="wide")
st.title("👥 Customer Demographics Dashboard")

AGE_ORDER = ["18-24", "25-34", "35-44", "45-54", "55+"]

@st.cache_data
def load_data():
    return pd.read_csv("data/customer_data_clean.csv")

df = load_data()

# ---- Sidebar filters ----
st.sidebar.header("Filters")
cities = st.sidebar.multiselect("City", sorted(df["City"].unique()), default=sorted(df["City"].unique()))
genders = st.sidebar.multiselect("Gender", sorted(df["Gender"].unique()), default=sorted(df["Gender"].unique()))
ages = st.sidebar.multiselect("Age group", AGE_ORDER, default=AGE_ORDER)

f = df[df["City"].isin(cities) & df["Gender"].isin(genders) & df["Age Group"].isin(ages)]
if f.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

# ---- KPI boxes ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(f):,}")
c2.metric("Average age", f"{f['Age'].mean():.0f}")
c3.metric("Average income", f"₹{f['Annual Income'].mean()/1e5:.1f} lakh")
c4.metric("Average yearly spend", f"₹{f['Total Spend'].mean()/1000:.0f}K")

# ---- Row 1 ----
left, right = st.columns(2)
age = f.groupby("Age Group")["Total Spend"].mean().reindex(AGE_ORDER).reset_index()
left.plotly_chart(px.bar(age, x="Age Group", y="Total Spend", title="Average Yearly Spend by Age Group"),
                  use_container_width=True)
city = f["City"].value_counts().reset_index()
city.columns = ["City", "Customers"]
right.plotly_chart(px.bar(city, x="Customers", y="City", orientation="h", title="Customers by City")
                   .update_yaxes(autorange="reversed"), use_container_width=True)

# ---- Row 2 ----
left, right = st.columns(2)
gen = f["Gender"].value_counts().reset_index()
gen.columns = ["Gender", "Customers"]
left.plotly_chart(px.pie(gen, names="Gender", values="Customers", title="Gender Split"),
                  use_container_width=True)
cat = pd.crosstab(f["Age Group"], f["Preferred Category"]).reindex(AGE_ORDER).reset_index()
cat = cat.melt(id_vars="Age Group", var_name="Category", value_name="Customers")
right.plotly_chart(px.bar(cat, x="Age Group", y="Customers", color="Category", barmode="stack",
                          title="Preferred Category by Age Group"), use_container_width=True)

# ---- Row 3: income vs spend and segments ----
st.plotly_chart(px.scatter(f, x="Annual Income", y="Total Spend", color="Segment", opacity=0.7,
                           title="Income vs Yearly Spend (coloured by customer segment)"),
                use_container_width=True)
