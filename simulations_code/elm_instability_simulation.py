import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('heat_index_dataset.csv')

print("Columns in dataset:", df.columns.tolist())

# Select relevant columns (including Heat Index HI)
df = df[['T2M', 'T2M_MAX', 'T2M_MIN', 'RH2M', 'WS2M', 'HI']]

# Prepare features and target
X = df[['T2M_MAX', 'T2M_MIN', 'RH2M', 'WS2M']].values
y = df['HI'].values  # Target: Heat Index (HI)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# ELM training function
def elm_train(X, y, hidden_size=50):
    input_size = X.shape[1]
    W = np.random.randn(hidden_size, input_size)  # Random input weights
    b = np.random.randn(hidden_size)               # Random biases
    H = sigmoid(np.dot(X, W.T) + b)
    H_pinv = np.linalg.pinv(H)
    beta = np.dot(H_pinv, y)  # Output weights
    return W, b, beta

# ELM prediction function
def elm_predict(X, W, b, beta):
    H = sigmoid(np.dot(X, W.T) + b)
    return np.dot(H, beta)

# Number of trials (adjust here)
num_trials = 100

mse_list = []

print("\nELM instability simulation using HI as target:\n")

for i in range(num_trials):
    W, b, beta = elm_train(X_train, y_train)
    y_pred = elm_predict(X_test, W, b, beta)
    mse = mean_squared_error(y_test, y_pred)
    mse_list.append(mse)
    print(f"Trial {i+1}: MSE = {mse:.5f}")

mean_mse = np.mean(mse_list)
std_mse = np.std(mse_list)

print(f"\nMean MSE: {mean_mse:.5f}, Std MSE: {std_mse:.5f}")

# Create plots directory if not exists
os.makedirs('plots', exist_ok=True)

trials = range(1, num_trials + 1)

# 1. Bar + Line plot with mean and std shading
plt.figure(figsize=(14, 6))

plt.bar(trials, mse_list, alpha=0.5, label='MSE per Trial', color='skyblue')
plt.plot(trials, mse_list, 'o-', color='red', label='MSE Trend')

plt.axhline(mean_mse, color='green', linestyle='--', label=f'Mean MSE: {mean_mse:.3f}')
plt.fill_between(trials, mean_mse - std_mse, mean_mse + std_mse, color='green', alpha=0.2, label='±1 Std Dev')

plt.xlabel('Trial')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('ELM Prediction Error Variability Using Heat Index (HI)')
plt.xticks(range(0, num_trials + 1, 5))  # Show ticks every 5 trials
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/elm_hi_mse_variability.png')
plt.show()
