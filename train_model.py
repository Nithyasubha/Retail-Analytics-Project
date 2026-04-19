import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv("sales.csv")

df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].map(lambda x: x.toordinal())

X = df[['day', 'store_id', 'holiday_flag', 'temperature', 'fuel_price', 'cpi']]
y = df['weekly_sales']

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open("forecast.pkl", "wb"))

print("Forecast model trained!")