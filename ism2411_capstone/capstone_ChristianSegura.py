


# M13 - Data quality issues observed
# 1. 
# 2. 
#



import pandas as pd

df = pd.read_csv("data/capstone_finance.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df.duplicated().sum())
print(df["Industry"].value_counts())
print(df["Region"].value_counts())
print(df["Loan Status"].value_counts())