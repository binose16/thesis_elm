import os
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Allow running the script directly by adding project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cores.enhanced_elm import EnhancedELM

# Load dataset
df = pd.read_csv('heat_index_with_HI.csv')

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

num_trials = 100
hidden_neurons = 50  

mse_list = []
optimal_hidden_list = []

print("\nEnhanced ELM instability simulation using HI as target:\n")

# Make assets directory if needed
os.makedirs('assets', exist_ok=True)

for i in range(num_trials):
    # Random subtrain/validation split for inner GA
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=i
    )

    model_ga = EnhancedELM(num_layers=2, random_state=i)
    optimal_hidden = model_ga.ga_optimize_hidden_neurons(
        X_subtrain, y_subtrain, X_val, y_val,
        min_hidden=1, max_hidden=1000,
        pop_size=12, generations=8, mutation_rate=0.2, random_state=i
    )
    optimal_hidden_list.append(optimal_hidden)
    model = EnhancedELM(hidden_neurons=optimal_hidden, num_layers=2, random_state=i)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mse_list.append(mse)
    print(f"Trial {i+1}: MSE = {mse:.5f}, Optimal Hidden = {optimal_hidden}")

mean_mse = np.mean(mse_list)
std_mse = np.std(mse_list)

print(f"\nMean MSE: {mean_mse:.5f}, Std MSE: {std_mse:.5f}")

# Save results text file
with open('assets/enhanced_elm_results.txt', 'w') as f:
    for i, mse in enumerate(mse_list):
        f.write(f"Trial {i+1}: MSE = {mse:.5f}\n")
    f.write(f"\nMean MSE: {mean_mse:.5f}, Std MSE: {std_mse:.5f}\n")

trials = range(1, num_trials + 1)

# 1. Bar + Line plot with mean and std shading
plt.figure(figsize=(14, 6))
plt.bar(trials, mse_list, alpha=0.5, label='MSE per Trial', color='skyblue')
plt.plot(trials, mse_list, 'o-', color='red', label='MSE Trend')
plt.axhline(mean_mse, color='green', linestyle='--', label=f'Mean MSE: {mean_mse:.3f}')
plt.fill_between(trials, mean_mse - std_mse, mean_mse + std_mse, color='green', alpha=0.2, label='±1 Std Dev')
plt.xlabel('Trial')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('Enhanced ELM Prediction Error Variability Using Heat Index (HI)')
plt.xticks(range(0, num_trials + 1, 5))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('assets/enhanced_elm_hi_mse_variability.png')
plt.show()

# 2. Boxplot of MSE
plt.figure(figsize=(6, 6))
plt.boxplot(mse_list, vert=True, patch_artist=True, boxprops=dict(facecolor='lightblue'))
plt.ylabel('Mean Squared Error (MSE)')
plt.title('Boxplot of MSE Across Enhanced ELM Trials')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig('assets/enhanced_elm_hi_mse_boxplot.png')
plt.show()

# 3. Histogram of MSE distribution
plt.figure(figsize=(8, 5))
plt.hist(mse_list, bins=15, color='mediumseagreen', edgecolor='black', alpha=0.7)
plt.axvline(mean_mse, color='red', linestyle='--', label=f'Mean: {mean_mse:.3f}')
plt.title('Histogram of MSE Across 100 Enhanced ELM Trials')
plt.xlabel('Mean Squared Error (MSE)')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('assets/enhanced_elm_hi_mse_histogram.png')
plt.show()
