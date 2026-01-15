import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# === ELM Class ===
class ELM:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.W = np.random.randn(self.hidden_size, self.input_size)
        self.b = np.random.randn(self.hidden_size)
    
    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-x))
    
    def train(self, X, y):
        H = self.sigmoid(np.dot(X, self.W.T) + self.b)
        self.beta = np.dot(np.linalg.pinv(H), y)
    
    def predict(self, X):
        H = self.sigmoid(np.dot(X, self.W.T) + self.b)
        return np.dot(H, self.beta)

# === Load CSV Dataset ===
df = pd.read_csv("heat_index_with_HI.csv")  # Replace with your actual CSV filename
df = df.dropna()

# === Features and Target ===
feature_columns = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M"]
X = df[feature_columns].values
y = df["HI"].values

# === Preprocessing ===
scaler = StandardScaler()
X = scaler.fit_transform(X)

# === Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Hidden Neuron Sizes (More Detailed for Graph)
hidden_sizes = [1,3,5,10, 20, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000]
train_rmse = []
test_rmse = []

print("Simulating ELM with different hidden neuron counts:\n")
for size in hidden_sizes:
    elm = ELM(input_size=X.shape[1], hidden_size=size)
    elm.train(X_train, y_train)
    
    y_train_pred = elm.predict(X_train)
    y_test_pred = elm.predict(X_test)
    
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    train_rmse.append(rmse_train)
    test_rmse.append(rmse_test)
    
    print(f"[Hidden Neurons: {size}] Train RMSE: {rmse_train:.4f}, Test RMSE: {rmse_test:.4f}")

# === Plot Results ===
plt.figure(figsize=(14, 7))

# Use index positions for uniform spacing
x_positions = list(range(len(hidden_sizes)))

plt.plot(x_positions, train_rmse,
         label="Train RMSE",
         marker='o', linewidth=2.5, markersize=7)

plt.plot(x_positions, test_rmse,
         label="Test RMSE",
         marker='s', linewidth=2.5, markersize=7)

# === Define regions ===
underfit_end = 3  # indices for underfitting region (adjust if needed)

# find index where overfitting starts (e.g., hidden neurons >= 1000)
overfit_start = hidden_sizes.index(1000) if 1000 in hidden_sizes else len(hidden_sizes) - 1

# === Shade Underfitting Region ===
plt.axvspan(
    -0.5, underfit_end + 0.5,
    alpha=0.15,
    label="Underfitting Region"
)

# === Shade Overfitting Region ===
plt.axvspan(
    overfit_start - 0.5, len(hidden_sizes) - 0.5,
    alpha=0.15,
    label="Overfitting Region"
)

# === Axis formatting ===
plt.xticks(x_positions, hidden_sizes, rotation=45, fontsize=10)
plt.yticks(fontsize=10)

plt.xlabel("Number of Hidden Neurons", fontsize=12)
plt.ylabel("RMSE", fontsize=12)
plt.title("Underfitting and Overfitting Behavior of ELM", fontsize=14)

plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout(pad=3.5)
plt.show()




