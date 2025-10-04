import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, Lasso

# 1) Read data
df = pd.read_csv("Auto.csv")

# 2) Prepare X and y
y = df['mpg']
X = df.drop(columns=['mpg', 'name', 'origin'])

# Convert non-numeric values (like '?') to NaN, then drop missing rows
X = X.apply(pd.to_numeric, errors='coerce')
y = pd.to_numeric(y, errors='coerce')
data = pd.concat([X, y], axis=1).dropna()
X, y = data.drop(columns=['mpg']), data['mpg']

# 3) Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4) Ridge and Lasso across multiple alphas
alphas = np.logspace(-4, 4, 50)
ridge_scores, lasso_scores = [], []

for a in alphas:
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=a, random_state=0, max_iter=10000))
    lasso = make_pipeline(StandardScaler(), Lasso(alpha=a, random_state=0, max_iter=10000))
    
    ridge.fit(X_train, y_train)
    lasso.fit(X_train, y_train)
    
    ridge_scores.append(ridge.score(X_test, y_test))
    lasso_scores.append(lasso.score(X_test, y_test))

ridge_scores, lasso_scores = np.array(ridge_scores), np.array(lasso_scores)

# 5) Find best alphas
best_ridge_idx = np.argmax(ridge_scores)
best_lasso_idx = np.argmax(lasso_scores)

best_ridge_alpha, best_ridge_score = alphas[best_ridge_idx], ridge_scores[best_ridge_idx]
best_lasso_alpha, best_lasso_score = alphas[best_lasso_idx], lasso_scores[best_lasso_idx]

print(f"Best Ridge alpha: {best_ridge_alpha:.6g}, R^2 = {best_ridge_score:.4f}")
print(f"Best Lasso alpha: {best_lasso_alpha:.6g}, R^2 = {best_lasso_score:.4f}")

# 6) Plot results
plt.figure(figsize=(8,5))
plt.plot(alphas, ridge_scores, marker='o', label='Ridge R^2')
plt.plot(alphas, lasso_scores, marker='s', label='Lasso R^2')
plt.xscale('log')
plt.xlabel("Alpha (log scale)")
plt.ylabel("R^2 on test set")
plt.title("R^2 vs Alpha (Ridge & Lasso)")
plt.legend()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.show()

# 7) Show coefficients of best models
best_ridge = make_pipeline(StandardScaler(), Ridge(alpha=best_ridge_alpha, random_state=0, max_iter=10000))
best_ridge.fit(X_train, y_train)

best_lasso = make_pipeline(StandardScaler(), Lasso(alpha=best_lasso_alpha, random_state=0, max_iter=10000))
best_lasso.fit(X_train, y_train)

coef_df = pd.DataFrame({
    'feature': X.columns,
    'ridge_coef': best_ridge.named_steps['ridge'].coef_,
    'lasso_coef': best_lasso.named_steps['lasso'].coef_
})
print("\nCoefficients (standardized features):")
print(coef_df)