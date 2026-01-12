import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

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

results = {"ELM": [], "ANN": [], "MLP": []}

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # scale inputs
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ELM 
    elm = ELM(n_hidden=10)
    elm.fit(X_train_s, y_train)
    y_pred_elm = elm.predict(X_test_s)
    rmse_elm = np.sqrt(mean_squared_error(y_test, y_pred_elm))
    results["ELM"].append(rmse_elm)

    # SINGLE-LAYER ANN
    ann = Sequential([
        Dense(32, activation='relu', input_shape=(X_train_s.shape[1],)),
        Dense(1)
    ])
    ann.compile(optimizer="adam", loss="mse")
    ann.fit(X_train_s, y_train, epochs=120, batch_size=16, verbose=0)

    y_pred_ann = ann.predict(X_test_s).flatten()
    rmse_ann = np.sqrt(mean_squared_error(y_test, y_pred_ann))
    results["ANN"].append(rmse_ann)

    # SINGLE-LAYER MLP
    mlp = Sequential([
        Dense(32, activation='tanh', input_shape=(X_train_s.shape[1],)),
        Dense(1)
    ])
    mlp.compile(optimizer="adam", loss="mse")
    mlp.fit(X_train_s, y_train, epochs=120, batch_size=16, verbose=0)

    y_pred_mlp = mlp.predict(X_test_s).flatten()
    rmse_mlp = np.sqrt(mean_squared_error(y_test, y_pred_mlp))
    results["MLP"].append(rmse_mlp)

# SUMMARY OF RESULTS
summary = {model: np.mean(rmses) for model, rmses in results.items()}

print("\nAVERAGE RMSE:")
for m, v in summary.items():
    print(f"{m}: {v:.4f}")

# PLOT RESULTS
plt.bar(summary.keys(), summary.values())
plt.ylabel("RMSE")
plt.title("Single Layer Algorithm: ELM vs ANN vs MLP")
plt.show()
