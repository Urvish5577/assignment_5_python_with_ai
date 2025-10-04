import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 0: Read the dataset
df = pd.read_csv("50_Startups.csv")  # make sure the file path is correct

# Step 1: Look at the columns
print("Columns in dataset:", df.columns.tolist())
# We have: R&D Spend, Administration, Marketing Spend, State, Profit

# Step 2: Check correlations (how variables are related to Profit)
corr_matrix = df.drop(columns=['State']).corr()
print("\nCorrelation matrix:\n", corr_matrix)
# Observation:
# - R&D Spend is very strongly linked to Profit (~0.97)
# - Marketing Spend also has a good correlation (~0.75)
# - Administration is not strongly linked (~0.20)
# - State is categorical, so we won’t use it for this simple model

# Step 3: Pick which variables to use
# We'll use 'R&D Spend' and 'Marketing Spend' because they have the most influence on Profit

# Step 4: Plot the relationships
fig, axes = plt.subplots(1, 2, figsize=(12,5))

axes[0].scatter(df['R&D Spend'], df['Profit'], alpha=0.7)
axes[0].set_xlabel('R&D Spend')
axes[0].set_ylabel('Profit')
axes[0].set_title('Profit vs R&D Spend')

axes[1].scatter(df['Marketing Spend'], df['Profit'], alpha=0.7, color='orange')
axes[1].set_xlabel('Marketing Spend')
axes[1].set_ylabel('Profit')
axes[1].set_title('Profit vs Marketing Spend')

plt.tight_layout()
plt.show()
# Observation from plots:
# Profit goes up almost linearly with R&D Spend.
# Marketing Spend also helps but is less clear.

# Step 5: Split data into training and testing sets (80% train, 20% test)
X = df[['R&D Spend', 'Marketing Spend']]
y = df['Profit']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Make predictions and check how good the model is
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print("\nTraining set performance:")
print(f"  RMSE (error): {train_rmse:.2f}")
print(f"  R² (fit):     {train_r2:.4f}")

print("\nTesting set performance:")
print(f"  RMSE (error): {test_rmse:.2f}")
print(f"  R² (fit):     {test_r2:.4f}")

"""
Summary of findings:
- R&D Spend is the most important factor for Profit.
- Marketing Spend also helps but less so.
- Administration and State do not add much in this simple model.
- The model predicts Profit very well (high R², low error).
- Simple linear regression works nicely with these two variables.
"""