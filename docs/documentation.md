# Documentation: Customer Demographics Study

## 1. Objective
Find out who the customers are and how age, gender, city, occupation and income connect with what they buy and how much they spend.

## 2. Data
- Raw file: `data/customer_data_raw.csv` (2,030 rows), created by `generate_data.py`.
- Clean file: `data/customer_data_clean.csv` (2,008 rows, 16 columns including Age Group, Income Band, Cluster and Segment).
- Columns: Customer ID, Age, Gender, City, Occupation, Annual Income, Spending Score, Total Spend, Purchases, Preferred Category, Membership, Signup Date.

## 3. Cleaning steps
| Problem | Fix |
|---|---|
| 22 duplicate rows | Removed |
| Gender written as `M`, `female ` | Made the spelling the same: Male, Female, Other |
| City written as `HYDERABAD ` | Removed spaces and fixed the capital letters |
| 8 wrong ages (0, -5, 150, 999 and others) | Treated ages outside 18 to 80 as missing |
| Missing Age | Filled with the median age |
| Missing Annual Income | Filled with the median income of the same occupation |
| Signup Date as text | Changed to a date type |
| No grouping columns | Added Age Group and Income Band |

## 4. Charts (in `outputs/`)
1. Age distribution
2. Gender split
3. Customers by city
4. Average spend by age group
5. Average spend by income band
6. Income vs spend
7. Preferred category by age group
8. Preferred category by gender
9. Income and spend by occupation
10. Membership level
11. Correlation heatmap
12. Customer segments
13. Actual vs predicted spend and feature importance

## 5. Models
- **K-Means clustering:** groups customers into 4 segments using Annual Income and Spending Score (both scaled).
- **Random Forest regression:** predicts Total Spend from Age, Annual Income, Gender, City, Occupation and Preferred Category. 80% of customers were used for training and 20% for testing. Result: R² 0.75, mean absolute error about ₹17,000.

## 6. Dashboard
Streamlit app (`dashboard/app.py`) with filters for City, Gender and Age group, four KPI boxes and five charts.

## 7. Limitations
- The data is synthetic, so real-world results will be different.
- Income was built into the data as the main driver of spend, so the strong link between them is expected.

## 8. Future work
Use a real customer dataset, test more models, and deploy the dashboard online.
