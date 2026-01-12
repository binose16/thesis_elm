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
def tscv_enhanced_elm(X_flat, y, splits=3, min_hidden=1, max_hidden=1000, num_layers=2):
    tscv = TimeSeriesSplit(n_splits=splits)
    scaler = StandardScaler()
    scores = []
    optimal_hidden_list = []
    for i, (train_idx, test_idx) in enumerate(tscv.split(X_flat)):
        X_train, X_test = X_flat[train_idx], X_flat[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)
        # GA inner split
        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            X_train_s, y_train, test_size=0.2, random_state=i)
        ga_model = EnhancedELM(num_layers=num_layers, random_state=i)
        optimal_hidden = ga_model.ga_optimize_hidden_neurons(
            X_subtrain, y_subtrain, X_val, y_val,
            min_hidden=1, max_hidden=1000,
            pop_size=12, generations=8, mutation_rate=0.2, random_state=i)
        optimal_hidden_list.append(optimal_hidden)
        model = EnhancedELM(hidden_neurons=optimal_hidden, num_layers=num_layers, random_state=i)
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        scores.append(rmse)
    return scores, optimal_hidden_list

# ---------------- TRAIN + EVALUATE ---------------- #
ts_splits = 3
results = {"EnhancedELM": [], "ANN": [], "LSTM": []}
opt_hidden = []

scores, hidden_chosen = tscv_enhanced_elm(X_flat, y, splits=ts_splits)
results["EnhancedELM"] = scores
opt_hidden = hidden_chosen

# --- ANN & LSTM ---
scaler = StandardScaler()
ts_cv = TimeSeriesSplit(n_splits=ts_splits)
for i, (train_idx, test_idx) in enumerate(ts_cv.split(X_flat)):
    X_train, X_test = X_flat[train_idx], X_flat[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)
    # ANN
    ann = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_s.shape[1],)),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    ann.compile(optimizer="adam", loss="mse")
    ann.fit(X_train_s, y_train, epochs=100, batch_size=32, verbose=0)
    y_pred_ann = ann.predict(X_test_s).flatten()
    rmse_ann = np.sqrt(mean_squared_error(y_test, y_pred_ann))
    results["ANN"].append(rmse_ann)
    # LSTM
    X_train_lstm = X_train_s.reshape((X_train_s.shape[0], 1, X_train_s.shape[1]))
    X_test_lstm = X_test_s.reshape((X_test_s.shape[0], 1, X_test_s.shape[1]))
    lstm = Sequential([
        LSTM(64, return_sequences=True, input_shape=(1, X_train_s.shape[1])),
        LSTM(32),
        Dense(1)
    ])
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(X_train_lstm, y_train, epochs=100, batch_size=32, verbose=0)
    y_pred_lstm = lstm.predict(X_test_lstm).flatten()
    rmse_lstm = np.sqrt(mean_squared_error(y_test, y_pred_lstm))
    results["LSTM"].append(rmse_lstm)

# ---------------- RESULTS ---------------- #
summary = {m: np.mean(v) for m, v in results.items() if v}
print("\nAverage RMSE per model:", summary)

# Save results
data_save = []
for i, (score, hidden) in enumerate(zip(results["EnhancedELM"], opt_hidden)):
    data_save.append(f"EnhancedELM Fold {i+1}: RMSE = {score:.5f}, Optimal Hidden = {hidden}")
for i, score in enumerate(results["ANN"]):
    data_save.append(f"ANN Fold {i+1}: RMSE = {score:.5f}")
for i, score in enumerate(results["LSTM"]):
    data_save.append(f"LSTM Fold {i+1}: RMSE = {score:.5f}")
with open("assets/elm_multilayer_results.txt", "w") as f:
    f.write("\n".join(data_save) + f"\n\nAverage RMSE per model: {summary}\n")

plt.bar(summary.keys(), summary.values())
plt.ylabel("RMSE")
plt.title("Heat Index Forecasting: Enhanced ELM vs ANN vs LSTM")
plt.tight_layout()
plt.savefig("assets/elm_multilayer_comparison.png")
plt.show()
