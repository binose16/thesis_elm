import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Allow running the script directly by adding project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cores.enhanced_elm import EnhancedELM

# TensorFlow / Keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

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

# ---------------- DATA ---------------- #
def compute_heat_index(T, RH):
    return -8.784695 + 1.61139411*T + 2.338549*RH - 0.14611605*T*RH - \
           0.012308094*T**2 - 0.016424828*RH**2 + 0.002211732*T**2*RH + \
           0.00072546*T*RH**2 - 0.000003582*T**2*RH**2

df = pd.read_csv("heat_index_with_HI.csv")
features = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M"]
if "HI" not in df.columns:
    df["HI"] = compute_heat_index(df["T2M"], df["RH2M"])
target = "HI"

lookback = 365
X, y = [], []
for i in range(len(df) - lookback):
    X.append(df[features].iloc[i:i+lookback].values)
    y.append(df[target].iloc[i+lookback])
X, y = np.array(X), np.array(y)
X_flat = X.reshape(X.shape[0], -1)

# --------------- Enhanced ELM ---------------- #
def tscv_enhanced_elm(X_flat, y, splits=3, min_hidden=1, max_hidden=1000, num_layers=2, output_file=None):
    tscv = TimeSeriesSplit(n_splits=splits)
    scaler = StandardScaler()
    scores = []
    optimal_hidden_list = []
    all_predictions = []
    all_actuals = []
    
    for i, (train_idx, test_idx) in enumerate(tscv.split(X_flat)):
        print(f"\n\n{'#'*80}")
        print(f"FOLD {i + 1} - Training samples: {len(train_idx)}, Test samples: {len(test_idx)}")
        print(f"{'#'*80}")
        
        X_train, X_test = X_flat[train_idx], X_flat[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        if i == 0:
            all_actuals = y_test.copy()
        
        X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)
        
        print(f"\n--- Training Enhanced ELM (GA Optimization) ---")
        # GA inner split
        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            X_train_s, y_train, test_size=0.2, random_state=i)
        ga_model = EnhancedELM(num_layers=num_layers, random_state=i)
        optimal_hidden = ga_model.ga_optimize_hidden_neurons(
            X_subtrain, y_subtrain, X_val, y_val,
            min_hidden=1, max_hidden=1000,
            pop_size=12, generations=8, mutation_rate=0.2, random_state=i)
        optimal_hidden_list.append(optimal_hidden)
        print(f"Optimal hidden neurons found: {optimal_hidden}")
        
        model = EnhancedELM(hidden_neurons=optimal_hidden, num_layers=num_layers, random_state=i)
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        
        if i == 0:
            all_predictions = preds.copy()
        
        rmse, _, _, _ = compute_rmse_detailed(y_test, preds, "EnhancedELM", i, output_file)
        scores.append(rmse)
    
    return scores, optimal_hidden_list, all_predictions, all_actuals

# ---------------- TRAIN + EVALUATE ---------------- #
ts_splits = 3
results = {"EnhancedELM": [], "ANN": [], "LSTM": []}
opt_hidden = []

# Create output directory if it doesn't exist
output_dir = Path("assets")
output_dir.mkdir(exist_ok=True)
output_file = output_dir / "elm_multilayer_detailed_results.txt"

# Clear previous results
if output_file.exists():
    output_file.unlink()

# Enhanced ELM
scores, hidden_chosen, elm_preds, elm_actuals = tscv_enhanced_elm(
    X_flat, y, splits=ts_splits, output_file=output_file)
results["EnhancedELM"] = scores
opt_hidden = hidden_chosen

# --- ANN & LSTM ---
scaler = StandardScaler()
ts_cv = TimeSeriesSplit(n_splits=ts_splits)
ann_preds = []
lstm_preds = []
ann_actuals = []

for i, (train_idx, test_idx) in enumerate(ts_cv.split(X_flat)):
    X_train, X_test = X_flat[train_idx], X_flat[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    if i == 0:
        ann_actuals = y_test.copy()
    
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)
    
    # ANN
    print(f"\n--- Training ANN ---")
    ann = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_s.shape[1],)),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    ann.compile(optimizer="adam", loss="mse")
    ann.fit(X_train_s, y_train, epochs=100, batch_size=32, verbose=0)
    y_pred_ann = ann.predict(X_test_s, verbose=0).flatten()
    
    if i == 0:
        ann_preds = y_pred_ann.copy()
    
    rmse_ann, _, _, _ = compute_rmse_detailed(y_test, y_pred_ann, "ANN", i, output_file)
    results["ANN"].append(rmse_ann)
    
    # LSTM
    print(f"\n--- Training LSTM ---")
    X_train_lstm = X_train_s.reshape((X_train_s.shape[0], 1, X_train_s.shape[1]))
    X_test_lstm = X_test_s.reshape((X_test_s.shape[0], 1, X_test_s.shape[1]))
    lstm = Sequential([
        LSTM(64, return_sequences=True, input_shape=(1, X_train_s.shape[1])),
        LSTM(32),
        Dense(1)
    ])
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(X_train_lstm, y_train, epochs=100, batch_size=32, verbose=0)
    y_pred_lstm = lstm.predict(X_test_lstm, verbose=0).flatten()
    
    if i == 0:
        lstm_preds = y_pred_lstm.copy()
    
    rmse_lstm, _, _, _ = compute_rmse_detailed(y_test, y_pred_lstm, "LSTM", i, output_file)
    results["LSTM"].append(rmse_lstm)

# ---------------- RESULTS ---------------- #
summary = {m: np.mean(v) for m, v in results.items() if v}

print(f"\n\n{'='*80}")
print("FINAL SUMMARY - AVERAGE RMSE ACROSS ALL FOLDS:")
print(f"{'='*80}")
for m, v in summary.items():
    print(f"{m}: {v:.4f}")
    print(f"  Individual fold RMSEs: {[f'{r:.4f}' for r in results[m]]}")

# Save summary results
data_save = []
data_save.append(f"\n{'='*80}")
data_save.append("FINAL SUMMARY - AVERAGE RMSE ACROSS ALL FOLDS:")
data_save.append(f"{'='*80}")
for i, (score, hidden) in enumerate(zip(results["EnhancedELM"], opt_hidden)):
    data_save.append(f"EnhancedELM Fold {i+1}: RMSE = {score:.5f}, Optimal Hidden = {hidden}")
for i, score in enumerate(results["ANN"]):
    data_save.append(f"ANN Fold {i+1}: RMSE = {score:.5f}")
for i, score in enumerate(results["LSTM"]):
    data_save.append(f"LSTM Fold {i+1}: RMSE = {score:.5f}")
data_save.append(f"\nAverage RMSE per model: {summary}")

with open(output_dir / "elm_multilayer_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(data_save) + "\n")

# Also append to detailed results
with open(output_file, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(data_save) + "\n")

# Create comprehensive plots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Bar plot of RMSEs
axes[0, 0].bar(summary.keys(), summary.values())
axes[0, 0].set_ylabel("RMSE")
axes[0, 0].set_title("Heat Index Forecasting: Enhanced ELM vs ANN vs LSTM")
axes[0, 0].grid(axis='y', alpha=0.3)

# Plot predictions vs actuals for first fold - Enhanced ELM
if len(elm_actuals) > 0:
    sample_size = min(100, len(elm_actuals))
    indices = np.arange(sample_size)
    axes[0, 1].plot(indices, elm_actuals[:sample_size], 'o-', label='Actual', alpha=0.7, markersize=4, linewidth=1.5)
    axes[0, 1].plot(indices, elm_preds[:sample_size], 's-', label='Enhanced ELM Predicted', alpha=0.7, markersize=3)
    axes[0, 1].set_xlabel("Sample Index")
    axes[0, 1].set_ylabel("Heat Index")
    axes[0, 1].set_title(f"Enhanced ELM: Predictions vs Actual (First {sample_size} samples, Fold 1)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

# Plot predictions vs actuals for first fold - ANN
if len(ann_actuals) > 0:
    sample_size = min(100, len(ann_actuals))
    indices = np.arange(sample_size)
    axes[1, 0].plot(indices, ann_actuals[:sample_size], 'o-', label='Actual', alpha=0.7, markersize=4, linewidth=1.5)
    axes[1, 0].plot(indices, ann_preds[:sample_size], 's-', label='ANN Predicted', alpha=0.7, markersize=3)
    axes[1, 0].set_xlabel("Sample Index")
    axes[1, 0].set_ylabel("Heat Index")
    axes[1, 0].set_title(f"ANN: Predictions vs Actual (First {sample_size} samples, Fold 1)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

# Plot predictions vs actuals for first fold - LSTM
if len(ann_actuals) > 0 and len(lstm_preds) > 0:
    sample_size = min(100, len(ann_actuals))
    indices = np.arange(sample_size)
    axes[1, 1].plot(indices, ann_actuals[:sample_size], 'o-', label='Actual', alpha=0.7, markersize=4, linewidth=1.5)
    axes[1, 1].plot(indices, lstm_preds[:sample_size], 's-', label='LSTM Predicted', alpha=0.7, markersize=3)
    axes[1, 1].set_xlabel("Sample Index")
    axes[1, 1].set_ylabel("Heat Index")
    axes[1, 1].set_title(f"LSTM: Predictions vs Actual (First {sample_size} samples, Fold 1)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / "elm_multilayer_comparison.png", dpi=150)
plt.show()

print(f"\nDetailed results saved to: {output_file}")
print(f"Summary results saved to: {output_dir / 'elm_multilayer_results.txt'}")
print(f"Plots saved to: {output_dir / 'elm_multilayer_comparison.png'}")
