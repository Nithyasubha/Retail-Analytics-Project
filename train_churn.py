import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load data
df = pd.read_csv("customers.csv")

# Encode categorical columns
le_gender = LabelEncoder()
le_contract = LabelEncoder()

df['gender'] = le_gender.fit_transform(df['gender'])
df['contract'] = le_contract.fit_transform(df['contract'])

# Features & target
X = df[['gender', 'age', 'tenure', 'monthly_charges', 'total_charges', 'contract']]
y = df['churn']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save everything
pickle.dump(model, open("churn.pkl", "wb"))
pickle.dump(le_gender, open("le_gender.pkl", "wb"))
pickle.dump(le_contract, open("le_contract.pkl", "wb"))

print("Churn model trained!")