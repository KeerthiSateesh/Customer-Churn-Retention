import pandas as pd

df = pd.read_csv("data/processed/churn_revenue_risk.csv")

def recommend(row):
    if row['Risk_Segment'] == "High Risk":
        return "Immediate discount offer + Personal call"
    elif row['Risk_Segment'] == "Medium Risk":
        return "Loyalty points + Service follow-up"
    else:
        return "Regular engagement & upsell offers"

df['Retention_Strategy'] = df.apply(recommend, axis=1)

df.to_csv("data/processed/churn_retention_final.csv", index=False)

print("Retention recommendation dataset created!")
