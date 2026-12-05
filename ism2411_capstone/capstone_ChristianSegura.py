"""
ISM2411 Capstone — Small-Business Loan Analysis
Author: Christian Segura
Date:   December 6, 2026

Business Questions:
  1. Did total profit grow or decline quarter over quarter, and which quarter changed the most?
  2. Which region has the highest average loan amount, and is it driven by more loans or larger loans?
  3. Which industry generated the most total profit, and was that consistent across all four regions?

AI Disclosure: [What, if anything, you used AI for]
"""


"""
M13 DATA QUALITY ISSUES
Dataset: capstone_finance.csv (Small-Business Loan Portfolio), 5,000 rows x 11 columns

1. Column names: contain spaces and capitals (Loan ID, Application Date, and Loan Amounts.
# 2. Dates: Application Date is text, with 30 blanks and mixed formats
#    (2025-01-01, 01/10/2025, "January 30 2025").
3. Money stored as text: Loan Amount and Profit are strings with "$" and commas
   (For example, "$1,624.82"), so they can't be summed until converted to float.
4. Negative amounts: Profit has negatives like "-$84,596.43", which appear on Default loans (losses).
5. Missing values: Region has 128 blanks and Credit Score has 91 blanks.
6. Impossible values: Employees has a max of 9999 (the mean is 25 and the median is 11),
   which is a placeholder, not a real business size.
# 7. Category typos: Industry has inconsistent capitalization and extra spaces
#    (For example, "RETAIL", " Restaurants") plus two misspellings like "Resturants" and "constrction".
# 8. Duplicates: 40 exact duplicate rows found with df.duplicated().sum().
"""





import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv("data/capstone_finance.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df["Industry"].value_counts())
print(df["Region"].value_counts())
print(df.duplicated().sum())
print(df["Application Date"].unique()[:50])

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names so they are easy to type and have no spaces
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Dates are in mixed formats, so let pandas read each one; bad ones become NaT
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
# Drop rows with no valid date because I can't place those loans in time
df = df.dropna(subset=["application_date"])

# # Convert money from text to float. (handles "$", commas, and negatives like "-$84,596.43")
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)

# Keep negative profits: they are real losses on defaulted loans

# Industry typos: fix case/spaces first, then the two misspellings
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})
print(df["industry"].value_counts())

# Blanks: Region -> "Unknown", credit_score -> median
df["region"] = df["region"].fillna("Unknown")
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Impossible value: employees of 9999 is a placeholder
df = df[df["employees"] != 9999]

# Duplicates: 40 exact repeat rows are the same loan entered twice, so keeping them would double count.
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["quarter"] = df["application_date"].dt.quarter
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print(df.describe())
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Did total profit grow or decline quarter over quarter, and which quarter changed the most?
quarterly = df.groupby("quarter")["profit"].sum()
print(quarterly)
print(quarterly.pct_change() * 100)

quarterly.plot(kind="bar")
plt.title("Total Profit by Quarter")
plt.xlabel("Quarter")
plt.ylabel("Total Profit ($)")
plt.tight_layout()
plt.savefig("charts/profit_by_quarter.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Total profit dropped from -$219,146 in Q1 to -$1,415,825 in Q2, the steepest decline, 
# then rebounded to +$601,167 in Q3 before falling back to -$202,706 in Q4.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Which region has the highest average loan amount, and is it driven by more loans or larger loans?
known = df[df["region"] != "Unknown"]
region_stats = known.groupby("region")["loan_amount"].agg(["count", "mean"])
print(region_stats)

region_stats["mean"].plot(kind="bar")
plt.title("Average Loan Amount by Region")
plt.xlabel("Region")
plt.ylabel("Average Loan Amount ($)")
plt.tight_layout()
plt.savefig("charts/avg_loan_by_region.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding (Q2): South Florida had the highest average loan amount at $103,605, just ahead of Central Florida ($103,394). 
# It also had the most loans among the top two (1,396 vs. 1,254), but Tampa Bay had 1,407 loans at the lowest average ($99,100),
# so the gap is small and driven mostly by loan size, not loan count.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Which industry generated the most total profit, and was that consistent across all four regions?
industry_region = known.groupby(["industry", "region"])["profit"].sum().unstack()
print(industry_region)

industry_region.plot(kind="bar")
plt.title("Total Profit by Industry and Region")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.tight_layout()
plt.savefig("charts/profit_by_industry_region.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding (Q3): Technology generated the most total profit ($1.92M) and was positive in all four regions,
# while Restaurants lost money in every region (-$4.56M total), so the top and bottom industries were consistent everywhere.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)