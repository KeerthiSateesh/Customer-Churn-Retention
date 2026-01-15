import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/processed/churn_cleaned.csv")

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("ML MODEL ACCURACY:", round(acc,4))

# Predict churn probability
df['Churn_Probability'] = model.predict_proba(X)[:,1]

# Revenue loss estimation
df['Revenue_Loss'] = df['MonthlyCharges'] * 12 * df['Churn_Probability']

# Risk Segmentation
def segment(p):
    if p > 0.7: return "High Risk"
    elif p > 0.4: return "Medium Risk"
    else: return "Low Risk"

df['Risk_Segment'] = df['Churn_Probability'].apply(segment)

df.to_csv("data/processed/churn_revenue_risk.csv", index=False)

print("Revenue loss & risk segmentation dataset created!")
