import os
import numpy as np
import pandas as pd
from pathlib import Path

out_dir = Path(__file__).resolve().parent / "samples"
out_dir.mkdir(parents=True, exist_ok=True)
np.random.seed(42)

# 1. Sales Performance Dataset (500 rows)
n = 500
regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Office Supplies", "Furniture", "Clothing", "Home & Garden"]
payments = ["Credit Card", "PayPal", "Bank Transfer", "Debit Card"]

customer_age = np.random.randint(18, 70, size=n)
region = np.random.choice(regions, size=n, p=[0.3, 0.25, 0.25, 0.2])
category = np.random.choice(categories, size=n, p=[0.3, 0.25, 0.2, 0.15, 0.1])
quantity = np.random.randint(1, 10, size=n)
unit_price = np.where(category == "Electronics", np.random.uniform(100, 800, n),
             np.where(category == "Furniture", np.random.uniform(80, 450, n),
             np.where(category == "Office Supplies", np.random.uniform(10, 60, n),
             np.random.uniform(20, 150, n)))).round(2)
discount_rate = np.random.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.3], size=n)
total_amount = (quantity * unit_price * (1 - discount_rate)).round(2)
# Introduce a few outliers in total amount
total_amount[np.random.choice(n, 5, replace=False)] *= 3.5
satisfaction = np.clip(np.random.normal(7.2, 1.8, n).round(1), 1.0, 10.0)
returned = np.random.choice(["Yes", "No"], size=n, p=[0.12, 0.88])
payment_method = np.random.choice(payments, size=n)

sales_df = pd.DataFrame({
    "TransactionID": [f"TX-{10000+i}" for i in range(n)],
    "CustomerAge": customer_age,
    "Region": region,
    "ProductCategory": category,
    "Quantity": quantity,
    "UnitPrice": unit_price,
    "DiscountRate": discount_rate,
    "TotalAmount": total_amount,
    "PaymentMethod": payment_method,
    "CustomerSatisfaction": satisfaction,
    "ReturnStatus": returned
})
# Introduce small missing values for cleaning demonstration
sales_df.loc[np.random.choice(n, 12, replace=False), "CustomerSatisfaction"] = np.nan
sales_df.loc[np.random.choice(n, 8, replace=False), "DiscountRate"] = np.nan
sales_df.to_csv(out_dir / "sales_performance.csv", index=False)

# 2. Customer Churn Dataset (600 rows)
n = 600
tenure = np.random.exponential(scale=20, size=n).clip(1, 72).astype(int)
contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
internet = np.random.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.4, 0.45, 0.15])
monthly_charges = np.where(internet == "Fiber optic", np.random.uniform(70, 115, n),
                  np.where(internet == "DSL", np.random.uniform(40, 75, n),
                  np.random.uniform(18, 30, n))).round(2)
total_charges = (tenure * monthly_charges + np.random.uniform(-10, 10, n)).round(2)
support_tickets = np.random.poisson(lam=np.where(contract == "Month-to-month", 2.2, 0.8), size=n)
# Probability of churn depends on contract, tickets, monthly charges
churn_logits = -1.5 + (monthly_charges - 70) * 0.03 + support_tickets * 0.45 - (tenure * 0.04)
churn_prob = 1 / (1 + np.exp(-churn_logits))
churn = np.where(np.random.rand(n) < churn_prob, "Yes", "No")

churn_df = pd.DataFrame({
    "CustomerID": [f"CUST-{20000+i}" for i in range(n)],
    "TenureMonths": tenure,
    "ContractType": contract,
    "InternetService": internet,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "NumSupportTickets": support_tickets,
    "OnlineSecurity": np.random.choice(["Yes", "No"], size=n, p=[0.4, 0.6]),
    "TechSupport": np.random.choice(["Yes", "No"], size=n, p=[0.38, 0.62]),
    "PaperlessBilling": np.random.choice(["Yes", "No"], size=n, p=[0.6, 0.4]),
    "Churn": churn
})
churn_df.loc[np.random.choice(n, 10, replace=False), "TotalCharges"] = np.nan
churn_df.to_csv(out_dir / "customer_churn.csv", index=False)

# 3. Student Performance Dataset (450 rows)
n = 450
gender = np.random.choice(["Female", "Male"], size=n)
parent_edu = np.random.choice(["High School", "Some College", "Associate Degree", "Bachelor Degree", "Master Degree"], size=n, p=[0.25, 0.3, 0.2, 0.15, 0.1])
study_hours = np.clip(np.random.normal(18, 6, n), 2, 40).round(1)
attendance = np.clip(np.random.normal(88, 8, n), 50, 100).round(1)
prep_course = np.random.choice(["Completed", "None"], size=n, p=[0.35, 0.65])

# Math, Reading, Writing scores influenced by study hours and prep
edu_bonus = pd.Series(parent_edu).map({"High School": 0, "Some College": 3, "Associate Degree": 5, "Bachelor Degree": 8, "Master Degree": 11}).values
prep_bonus = np.where(prep_course == "Completed", 7, 0)
math_score = np.clip(50 + study_hours * 0.8 + edu_bonus + prep_bonus + np.random.normal(0, 7, n), 20, 100).round().astype(int)
reading_score = np.clip(52 + study_hours * 0.7 + edu_bonus + prep_bonus + np.random.normal(0, 6, n), 25, 100).round().astype(int)
writing_score = np.clip(51 + study_hours * 0.75 + edu_bonus + prep_bonus + np.random.normal(0, 6, n), 22, 100).round().astype(int)
passed = np.where((math_score + reading_score + writing_score) / 3 >= 60, "Pass", "Fail")

student_df = pd.DataFrame({
    "StudentID": [f"STD-{30000+i}" for i in range(n)],
    "Gender": gender,
    "ParentalEducation": parent_edu,
    "StudyHoursPerWeek": study_hours,
    "AttendanceRate": attendance,
    "TestPreparationCourse": prep_course,
    "ExtracurricularActivities": np.random.choice(["Yes", "No"], size=n, p=[0.55, 0.45]),
    "MathScore": math_score,
    "ReadingScore": reading_score,
    "WritingScore": writing_score,
    "ExamResult": passed
})
student_df.to_csv(out_dir / "student_performance.csv", index=False)

# 4. Employee Attrition Dataset (400 rows)
n = 400
dept = np.random.choice(["Sales", "Research & Development", "Human Resources"], size=n, p=[0.35, 0.55, 0.10])
age = np.random.randint(22, 60, size=n)
years_at_company = np.clip(np.random.exponential(5, n), 0, age - 21).astype(int)
monthly_income = (2500 + age * 80 + years_at_company * 250 + np.random.normal(0, 600, n)).round(2)
job_satisfaction = np.random.randint(1, 5, size=n)
work_life_balance = np.random.randint(1, 5, size=n)
overtime = np.random.choice(["Yes", "No"], size=n, p=[0.3, 0.7])
attrition_prob = 0.1 + (overtime == "Yes")*0.2 + (5 - job_satisfaction)*0.08 - (years_at_company*0.01)
attrition = np.where(np.random.rand(n) < np.clip(attrition_prob, 0.05, 0.85), "Yes", "No")

employee_df = pd.DataFrame({
    "EmployeeID": [f"EMP-{40000+i}" for i in range(n)],
    "Age": age,
    "Department": dept,
    "MonthlyIncome": monthly_income,
    "YearsAtCompany": years_at_company,
    "JobSatisfaction": job_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "OverTime": overtime,
    "PerformanceRating": np.random.choice([3, 4], size=n, p=[0.8, 0.2]),
    "Attrition": attrition
})
employee_df.to_csv(out_dir / "employee_attrition.csv", index=False)

# 5. Marketing Campaign Dataset (350 rows)
n = 350
channel = np.random.choice(["Google Ads", "Facebook", "Email", "LinkedIn", "TikTok"], size=n)
budget = np.random.uniform(500, 8000, n).round(2)
cpm = np.where(channel == "LinkedIn", 25, np.where(channel == "Google Ads", 15, 8))
impressions = ((budget / cpm) * 1000 + np.random.normal(0, 5000, n)).clip(2000).astype(int)
ctr = np.where(channel == "Email", np.random.uniform(2.5, 6.0, n), np.random.uniform(0.8, 3.5, n)).round(2)
clicks = (impressions * (ctr / 100)).astype(int)
conversion_rate = np.where(channel == "Email", np.random.uniform(3.0, 8.0, n), np.random.uniform(1.0, 4.5, n)).round(2)
conversions = (clicks * (conversion_rate / 100)).astype(int)
cpa = np.where(conversions > 0, (budget / conversions).round(2), budget)
roi = np.where(budget > 0, ((conversions * 65 - budget) / budget * 100).round(1), 0.0)

marketing_df = pd.DataFrame({
    "CampaignID": [f"CMP-{50000+i}" for i in range(n)],
    "MarketingChannel": channel,
    "Budget": budget,
    "Impressions": impressions,
    "CTR_Percent": ctr,
    "Clicks": clicks,
    "ConversionRate_Percent": conversion_rate,
    "Conversions": conversions,
    "CostPerAcquisition": cpa,
    "ROI_Percent": roi
})
marketing_df.to_csv(out_dir / "marketing_campaign.csv", index=False)

print("Generated all 5 realistic sample datasets successfully.")
