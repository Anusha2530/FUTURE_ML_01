import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("stores_sales_forecasting.csv", encoding='latin1')

# Convert Order Date
data['Order Date'] = pd.to_datetime(data['Order Date'])

# Create Year and Month
data['Year'] = data['Order Date'].dt.year
data['Month'] = data['Order Date'].dt.month

# Group sales by Year and Month
monthly_sales = data.groupby(['Year','Month'])['Sales'].sum().reset_index()

print(monthly_sales.head())

# Features
X = monthly_sales[['Year','Month']]
y = monthly_sales['Sales']

# Train model
model = LinearRegression()
model.fit(X,y)

# Predict for 2018 months
future = pd.DataFrame({
'Year':[2018]*12,
'Month':[1,2,3,4,5,6,7,8,9,10,11,12]
})

future_sales = model.predict(future)

print("\n2018 Sales Prediction:")
print(future_sales)

# Create date column for historical data
monthly_sales['Date'] = pd.to_datetime(monthly_sales[['Year','Month']].assign(DAY=1))

# Create date column for predicted data
future['Date'] = pd.to_datetime(future[['Year','Month']].assign(DAY=1))
future['Predicted Sales'] = future_sales

# Plot graph
# Plot graph
plt.figure(figsize=(10,5))

# Historical sales graph
plt.plot(monthly_sales['Date'], monthly_sales['Sales'],
         marker='o', color='blue', label="Historical Sales")

# Predicted 2018 graph
plt.plot(future['Date'], future['Predicted Sales'],
         marker='o', color='red', linestyle='--', label="2018 Predicted Sales")

plt.title("Sales Forecast with 2018 Prediction")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)

plt.show()