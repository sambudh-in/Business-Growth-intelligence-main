
import pandas as pd
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the original dataset
file_path = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

# Basic dataset inspection
print("\n========== CUSTOMER CHURN DATA ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset inspection completed!")


# ==========================================
# BUSINESS KPI ANALYSIS
# ==========================================

# Convert financial columns into numeric format
df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Calculate key business metrics
total_customers = len(df)
customers_lost = (df["Churn"] == "Yes").sum()
customers_retained = (df["Churn"] == "No").sum()

churn_rate = (customers_lost / total_customers) * 100
retention_rate = (customers_retained / total_customers) * 100

monthly_revenue = df["MonthlyCharges"].sum()

# Display business KPIs
print("\n========== BUSINESS KPI REPORT ==========")
print(f"Total Customers: {total_customers}")
print(f"Customers Lost: {customers_lost}")
print(f"Customers Retained: {customers_retained}")
print(f"Customer Churn Rate: {churn_rate:.2f}%")
print(f"Customer Retention Rate: {retention_rate:.2f}%")
print(f"Total Monthly Charges: ${monthly_revenue:,.2f}")

print("\n========== CONTRACT ANALYSIS ==========")

contract_analysis = df.groupby("Contract").agg(
    Total_Customers=("Churn", "count"),
    Customers_Lost=("Churn", lambda x: (x == "Yes").sum())
)

contract_analysis["Churn_Rate"] = (
    contract_analysis["Customers_Lost"]
    / contract_analysis["Total_Customers"] * 100
)

print(contract_analysis.round(2))
