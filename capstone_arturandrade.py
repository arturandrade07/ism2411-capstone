
#ISM2411 Capstone - Small-Business Loan Portfolio Analysis
#Author: Artur Andrade
#Date:   6/12/2026

#Business Questions:
#1. How does the default rate change as credit scores fall?
#2. Which industries make the bank money, and which lose it?
#3. Do riskier borrowers pay enough extra interest to cover the losses?

#AI Disclosure: Claude AI used for help in commiting and checking the code and comments for mistakes. 


import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("charts", exist_ok=True) # makes the charts folder if it is not there

# 1. LOAD 
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Problems:
# - column names have spaces and capitals. Not following a pattern. 
# - some dates are blank, others in a different format, for example 03/14/2025, March 15 2025
# - Loan Amount and Profit are recognized as text because of the $ and ,
# - negative profit represents the money the bank lost when a loan defaulted
# - there are cases in which the industry is spelt incorrectly. Sometimes wrong capitals, extra spaces, and misspelt
# - Region has 128 and Credit Score has 91 blank entries
# - 40 rows are exact duplicates
# - 3 loans with 9999 employees, not a small business


# 2. CLEAN
df.columns = df.columns.str.lower().str.replace(" ", "_")

# same loan entered twice would count its profit twice
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# bad dates become NaT. Still going to keep these because none of the questions filter date.
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
print("Bad dates:", df["application_date"].isna().sum())

# take out "$" and "," so the money columns become numbers
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
df["profit"] = df["profit"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)

# negative profit stays, it is a real loss on a default.
print("Loans that lost money:", (df["profit"] < 0).sum())

# fix capitals and spaces first, then the misspellings value_counts still shows
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})

# region is not filtered in the questions, creating label for the blanks
df["region"] = df["region"].fillna("Unknown")

# Not filling credit score with the median. Q1 is about credit score so a fake score
# would put those loans in the middle group. They just get left out of Q1 and Q3
print("No credit score:", df["credit_score"].isna().sum())

# keeping Current loans even though their profit is only "so far". Some may still default, so the real losses for the risky groups are 
# probably even bigger than what I show.

# 9999 employees is a placeholder
df = df[df["employees"] != 9999]

print("Clean shape:", df.shape)


# 3. DERIVED COLUMNS 
df["defaulted"] = df["loan_status"] == "Default"

# 5 equal-sized groups so every group has about the same number of loans
df["credit_group"] = pd.qcut(df["credit_score"], 5, labels=["Bottom 20%", "20-40%", "40-60%", "60-80%", "Top 20%"])
print(df.groupby("credit_group", observed=True)["credit_score"].agg(["min", "max", "count"])) # score range of each group


# 4. DESCRIPTIVE SUMMARY 
print("\nDescriptive stats (clean):")
print(df.describe())
print(df["loan_status"].value_counts())
print(f"Total lent: ${df['loan_amount'].sum():,.0f}")
print(f"Total profit so far: ${df['profit'].sum():,.0f}")
print(f"Default rate: {df['defaulted'].mean() * 100:.1f}%")


# 5. BUSINESS QUESTION 1 
# How does the default rate change as credit scores fall?
# bar chart because the credit groups are separate groups
print("\n Question 1")
credit = df.groupby("credit_group", observed=True)["defaulted"].mean().reset_index()
credit["default_pct"] = credit["defaulted"] * 100

print(credit)

plt.figure(figsize=(10, 6))
plt.bar(credit["credit_group"], credit["default_pct"], color="firebrick")
plt.title("Default Rate by Credit Score")
plt.xlabel("Owner's Credit Score Group")
plt.ylabel("Loans in Default (%)")
plt.savefig("charts/q1_default_rate_by_credit.png", dpi=150, bbox_inches="tight") # save before show or the file is blank
plt.show()

worst = credit.iloc[0]
best = credit.iloc[-1]
print(f"Bottom 20% defaults {worst['default_pct']:.1f}% of the time, top 20% only {best['default_pct']:.1f}%.")
# The bottom 20% (520-642) defaults 19.7% of the time vs 3.8% for the top 20% (737-830), about 5x more.
# Below 676 the default rate jumps (8.5% -> 13.1% -> 19.7%), so the bank should set a minimum score of 676.


#  6. BUSINESS QUESTION 2
# Which industries make the bank money, and which lose it?
# profit per $ lent, so big and small industries can be compared fairly
print("\n Question 2")
industry = df.groupby("industry").agg({"profit": "sum", "loan_amount": "sum", "defaulted": "mean"}).reset_index()
industry["return_pct"] = industry["profit"] / industry["loan_amount"] * 100
industry = industry.sort_values("return_pct")

print(industry)

# green if the industry makes money, red if it loses money
colors = []
for p in industry["return_pct"]:
    if p < 0:
        colors.append("firebrick")
    else:
        colors.append("seagreen")

plt.figure(figsize=(10, 6))
plt.barh(industry["industry"], industry["return_pct"], color=colors)
plt.axvline(0, color="black")
plt.title("Bank Profit per $ Lent by Industry (Defaults Included)")
plt.xlabel("Profit as % of Amount Lent")
plt.ylabel("Industry")
plt.savefig("charts/q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

top = industry.iloc[-1]
bottom = industry.iloc[0]
print(f"{top['industry']} kept {top['return_pct']:.1f}% of what it lent. {bottom['industry']} kept {bottom['return_pct']:.1f}%.")
# Technology (3.2%), Professional Services (2.4%) and Healthcare (2.3%) make the most per dollar lent, Transportation industry being barely positive at 0.4% 
# return. Restaurants lose the most money per dollar lent (-6.6%) and default 19.8%. While the top 3 highest earners per dollar lent are around 5% default. 
# Construction, retail, and agriculture industries also lose money. The bank should now only lend in the Technology, Professional Services, and Healthcare 
# industries.


# 7. BUSINESS QUESTION 3 
# Do riskier borrowers pay enough extra interest to cover the losses?
# return = profit / amount lent, so it can be compared to the interest rate
print("\n Question 3")
credit2 = df.groupby("credit_group", observed=True).agg({"interest_rate": "mean", "profit": "sum", "loan_amount": "sum"})
credit2["return_pct"] = credit2["profit"] / credit2["loan_amount"] * 100

print(credit2)

credit2[["interest_rate", "return_pct"]].plot(kind="bar", figsize=(10, 6), color=["gray", "seagreen"])
plt.legend(["Average interest rate", "Return kept (profit / lent)"])
plt.axhline(0, color="black") # line at 0 so you can see which groups lose money
plt.title("Interest Rate Charged vs. What the Bank Keeps")
plt.xlabel("Owner's Credit Score Group")
plt.ylabel("Percent of Amount Lent (%)")
plt.xticks(rotation=0)
plt.savefig("charts/q3_rate_vs_return_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Bottom 20% pays {credit2['interest_rate'].iloc[0]:.1f}% interest but the bank keeps {credit2['return_pct'].iloc[0]:.1f}%.")
print(f"Top 20% pays {credit2['interest_rate'].iloc[-1]:.1f}% interest and the bank keeps {credit2['return_pct'].iloc[-1]:.1f}%.")
# The Bottom 20% pays 13.1% interest and 20-40% pays 11.1%, but both still lose money (-3.2% and -2.1%).
# From 40-60% to 20-40% defaults jump 8.5% -> 13.1% but interest only goes 10% -> 11.1%, so the extra interest doesn't cover it.
# Bank should set a 676 floor or raise rates for the bottom 2 groups until they are profitable.


#  8. SAVE CLEAN DATA 
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
