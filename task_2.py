import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 0: Read dataset
df = pd.read_csv("50_Startups.csv")  # adjust path if needed

# Step 1: Identify variables
print("Columns in dataset:", df.columns.tolist())

# Step 2: Correlation between numerical variables
corr_matrix = df.drop(columns=['State']).corr()
print("\nCorrelation matrix:\n", corr_matrix)

# Step 3: Justification for explanatory variables
"""
- 'R&D Spend' (corr ~ 0.973) and 'Marketing Spend' (corr ~ 0.748) 
   chosen as predictors of Profit
"""

# Step 4: Plot explanatory variables vs Profit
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

# Step 5: Train/test split (80/20)
X = df[['R&D Spend', 'Marketing Spend']]
y = df['Profit']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Compute metrics
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print("\nTraining set performance:")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  R²:   {train_r2:.4f}")

print("\nTesting set performance:")
print(f"  RMSE: {test_rmse:.2f}")
print(f"  R²:   {test_r2:.4f}")