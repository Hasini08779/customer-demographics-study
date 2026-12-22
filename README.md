# Customer Demographics Study

**Intern ID:** CIS1306
**Full Name:** Darsi Hasini
**No. of Weeks:** 4 Weeks
**Project Name:** Customer Demographics Study
**Internship:** CODTECH IT Solutions, Data Analytics

---

## Project Scope

In this project I studied who a business's customers are. I looked at their age, gender, city, occupation and income, and checked how these details connect with what they buy and how much they spend.

The work covers the full analytics flow: cleaning the data, making charts, finding insights, grouping customers into segments, predicting yearly spend, and building an interactive dashboard.

## Dataset

I used a dummy (made-up) customer dataset, created with `generate_data.py`. It has about 2,000 customers.

Columns: Customer ID, Age, Gender, City, Occupation, Annual Income, Spending Score, Total Spend, Purchases, Preferred Category, Membership, Signup Date.

The raw file has some problems on purpose, so that I could practise data cleaning: duplicate customers, wrong ages (like 0 and 999), messy text (like `M`, `female ` and `HYDERABAD `) and missing values.

## What I did

1. **Data cleaning:** removed 22 duplicate rows, fixed the Gender and City text, replaced 8 wrong ages, filled missing Age and Income values, and added Age Group and Income Band columns.
2. **Visualization:** made 11 charts, including age distribution, gender split, customers by city, spend by age group and income band, income vs spend, preferred category by age group, and a correlation heatmap.
3. **Analysis:** wrote down 8 findings from the charts (listed below).
4. **Customer segments:** used K-Means clustering to group customers into 4 segments: Premium Spenders, Regular Spenders, Careful Savers and Budget Customers.
5. **Prediction:** built a Random Forest model that predicts a customer's yearly spend. On test customers it gave R² = 0.75 and an average error of about ₹17,000.
6. **Dashboard:** built a Streamlit dashboard with filters for city, gender and age group.

## What I found

- The biggest age group is 25-34 (35% of customers), and the 35-44 group spends the most per person.
- Income is the strongest link with spending (correlation 0.86). Age and gender matter much less.
- Young customers (18-24) prefer Electronics, and customers aged 55+ prefer Home & Kitchen.
- Hyderabad has the most customers. Bengaluru has the highest average spend, but only slightly.
- Gold members are only 12% of customers but bring about 33% of the total spend.
- Premium Spenders are the smallest segment but spend the most per person, about ₹1.5 lakh a year.

## Output images

![Age distribution](outputs/01_age_distribution.png)
![Spend by age group](outputs/04_spend_by_age_group.png)
![Category by age group](outputs/07_category_by_age_group.png)
![Customer segments](outputs/12_customer_segments.png)

All charts are saved in the `outputs` folder. The dashboard screenshots are also in that folder.

## Folder structure

```
customer-demographics-study/
├── data/            raw and cleaned dataset
├── notebooks/       main analysis notebook
├── dashboard/       Streamlit dashboard (app.py)
├── outputs/         charts and screenshots
├── docs/            documentation
├── generate_data.py code that creates the dummy dataset
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/customer_demographics_study.ipynb
python3 -m streamlit run dashboard/app.py
```

Run the dashboard command from the main project folder.

## Tools used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Plotly, Streamlit, Jupyter Notebook.

