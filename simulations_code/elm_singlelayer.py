import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Helper function to compute and display detailed RMSE breakdown
def compute_rmse_detailed(y_true, y_pred, model_name, fold_num, output_file=None):
    """
    Compute RMSE step-by-step and show predictions vs actuals
    """
    errors = y_true - y_pred
    squared_errors = errors ** 2
    mse = np.mean(squared_errors)
    rmse = np.sqrt(mse)
    
    # Create detailed breakdown
    breakdown = []
    breakdown.append(f"\n{'='*80}")
    breakdown.append(f"{model_name} - Fold {fold_num + 1} - RMSE Computation Breakdown")
    breakdown.append(f"{'='*80}")
    breakdown.append(f"\nTotal test samples: {len(y_true)}")
    breakdown.append(f"\nStep 1: Compute errors (Actual - Predicted)")
    breakdown.append(f"  Sample of first 10 errors:")
    for i in range(min(10, len(errors))):
        breakdown.append(f"    Sample {i+1}: {y_true[i]:.4f} - {y_pred[i]:.4f} = {errors[i]:.4f}")
    
    breakdown.append(f"\nStep 2: Square the errors")
    breakdown.append(f"  Sample of first 10 squared errors:")
    for i in range(min(10, len(squared_errors))):
        breakdown.append(f"    Sample {i+1}: ({errors[i]:.4f})^2 = {squared_errors[i]:.4f}")
    
    breakdown.append(f"\nStep 3: Compute Mean Squared Error (MSE)")
    breakdown.append(f"  MSE = Mean of all squared errors")
    breakdown.append(f"  MSE = {mse:.6f}")
    
    breakdown.append(f"\nStep 4: Compute Root Mean Squared Error (RMSE)")
    breakdown.append(f"  RMSE = sqrt(MSE)")
    breakdown.append(f"  RMSE = sqrt({mse:.6f}) = {rmse:.6f}")
    
    breakdown.append(f"\nSummary Statistics:")
    breakdown.append(f"  Mean Actual: {np.mean(y_true):.4f}")
    breakdown.append(f"  Mean Predicted: {np.mean(y_pred):.4f}")
    breakdown.append(f"  Mean Error: {np.mean(errors):.4f}")
    breakdown.append(f"  Std Error: {np.std(errors):.4f}")
    breakdown.append(f"  Min Error: {np.min(errors):.4f}")
    breakdown.append(f"  Max Error: {np.max(errors):.4f}")
    
    # Show sample predictions vs actuals
    breakdown.append(f"\nSample Predictions vs Actual Values (first 20):")
    breakdown.append(f"{'Index':<8} {'Actual':<12} {'Predicted':<12} {'Error':<12} {'Squared Error':<15}")
    breakdown.append(f"{'-'*70}")
    for i in range(min(20, len(y_true))):
        breakdown.append(f"{i+1:<8} {y_true[i]:<12.4f} {y_pred[i]:<12.4f} {errors[i]:<12.4f} {squared_errors[i]:<15.4f}")
    
    result = "\n".join(breakdown)
    print(result)
    
    if output_file:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(result + "\n")
    
    return rmse, errors, squared_errors, mse

# COMPUTE HEAT INDEX
def compute_heat_index(T, RH):
    return -8.784695 + 1.61139411*T + 2.338549*RH - 0.14611605*T*RH - \
           0.012308094*T**2 - 0.016424828*RH**2 + 0.002211732*T**2*RH + \
           0.00072546*T*RH**2 - 0.000003582*T**2*RH**2

# LOAD DATA
df = pd.read_csv("heat_index_with_HI.csv")  

features = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M"]

if "HI" not in df.columns:
    df["HI"] = compute_heat_index(df["T2M"], df["RH2M"])

X = df[features].values
y = df["HI"].values

# SINGLE-LAYER ELM CLASS
class ELM:
    def __init__(self, n_hidden=10):   
        self.n_hidden = n_hidden

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        rng = np.random.default_rng()
        self.W = rng.standard_normal((X.shape[1], self.n_hidden))
        self.b = rng.standard_normal(self.n_hidden)

        H = self._sigmoid(X @ self.W + self.b)
        self.beta = np.linalg.pinv(H) @ y

    def predict(self, X):
        H = self._sigmoid(X @ self.W + self.b)
        return H @ self.beta

# TRAIN + EVALUATE USING TIME SERIES SPLIT
tscv = TimeSeriesSplit(n_splits=3)
scaler = StandardScaler()

# Create output directory if it doesn't exist
output_dir = Path("assets")
output_dir.mkdir(exist_ok=True)
output_file = output_dir / "elm_singlelayer_detailed_results.txt"

# Clear previous results
if output_file.exists():
    output_file.unlink()

results = {"ELM": [], "ANN": [], "MLP": []}
all_predictions = {"ELM": [], "ANN": [], "MLP": []}
all_actuals = []

for fold_num, (train_idx, test_idx) in enumerate(tscv.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    if fold_num == 0:
        all_actuals = y_test.copy()

    # scale inputs
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"\n\n{'#'*80}")
    print(f"FOLD {fold_num + 1} - Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"{'#'*80}")

    # ELM 
    print(f"\n--- Training ELM ---")
    elm = ELM(n_hidden=10)
    elm.fit(X_train_s, y_train)
    y_pred_elm = elm.predict(X_test_s)
    rmse_elm, _, _, _ = compute_rmse_detailed(y_test, y_pred_elm, "ELM", fold_num, output_file)
    results["ELM"].append(rmse_elm)
    if fold_num == 0:
        all_predictions["ELM"] = y_pred_elm.copy()

    # SINGLE-LAYER ANN
    print(f"\n--- Training ANN ---")
    ann = Sequential([
        Dense(32, activation='relu', input_shape=(X_train_s.shape[1],)),
        Dense(1)
    ])
    ann.compile(optimizer="adam", loss="mse")
    ann.fit(X_train_s, y_train, epochs=120, batch_size=16, verbose=0)

    y_pred_ann = ann.predict(X_test_s).flatten()
    rmse_ann, _, _, _ = compute_rmse_detailed(y_test, y_pred_ann, "ANN", fold_num, output_file)
    results["ANN"].append(rmse_ann)
    if fold_num == 0:
        all_predictions["ANN"] = y_pred_ann.copy()

    # SINGLE-LAYER MLP
    print(f"\n--- Training MLP ---")
    mlp = Sequential([
        Dense(32, activation='tanh', input_shape=(X_train_s.shape[1],)),
        Dense(1)
    ])
    mlp.compile(optimizer="adam", loss="mse")
    mlp.fit(X_train_s, y_train, epochs=120, batch_size=16, verbose=0)

    y_pred_mlp = mlp.predict(X_test_s).flatten()
    rmse_mlp, _, _, _ = compute_rmse_detailed(y_test, y_pred_mlp, "MLP", fold_num, output_file)
    results["MLP"].append(rmse_mlp)
    if fold_num == 0:
        all_predictions["MLP"] = y_pred_mlp.copy()

# SUMMARY OF RESULTS
summary = {model: np.mean(rmses) for model, rmses in results.items()}

print(f"\n\n{'='*80}")
print("FINAL SUMMARY - AVERAGE RMSE ACROSS ALL FOLDS:")
print(f"{'='*80}")
for m, v in summary.items():
    print(f"{m}: {v:.4f}")
    print(f"  Individual fold RMSEs: {[f'{r:.4f}' for r in results[m]]}")

# Save summary to file
with open(output_file, "a", encoding="utf-8") as f:
    f.write(f"\n\n{'='*80}\n")
    f.write("FINAL SUMMARY - AVERAGE RMSE ACROSS ALL FOLDS:\n")
    f.write(f"{'='*80}\n")
    for m, v in summary.items():
        f.write(f"{m}: {v:.4f}\n")
        f.write(f"  Individual fold RMSEs: {[f'{r:.4f}' for r in results[m]]}\n")

# PLOT RESULTS
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Bar plot of RMSEs
axes[0].bar(summary.keys(), summary.values())
axes[0].set_ylabel("RMSE")
axes[0].set_title("Single Layer Algorithm: ELM vs ANN vs MLP")
axes[0].grid(axis='y', alpha=0.3)

# Plot predictions vs actuals for first fold
if len(all_actuals) > 0:
    sample_size = min(100, len(all_actuals))
    indices = np.arange(sample_size)
    axes[1].plot(indices, all_actuals[:sample_size], 'o-', label='Actual', alpha=0.7, markersize=4)
    for model_name, preds in all_predictions.items():
        if len(preds) > 0:
            axes[1].plot(indices, preds[:sample_size], 's-', label=f'{model_name} Predicted', alpha=0.7, markersize=3)
    axes[1].set_xlabel("Sample Index")
    axes[1].set_ylabel("Heat Index")
    axes[1].set_title(f"Predictions vs Actual (First {sample_size} samples, Fold 1)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / "elm_singlelayer_comparison.png", dpi=150)
plt.show()

print(f"\nDetailed results saved to: {output_file}")
print(f"Plots saved to: {output_dir / 'elm_singlelayer_comparison.png'}")
