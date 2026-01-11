# How Forecast Comparison and Metrics Work

## Overview
This document explains how the system compares forecasts to actual values to calculate metrics like RMSE, MSE, MAE, and Accuracy.

## Data Flow

### Step 1: Data Loading and Splitting
**File:** `cores/preprocessing.py` → `load_and_preprocess_data()`

```
Original Dataset (CSV)
    ↓
Split into:
    ├── Training Data (80%) → Used to train the model
    ├── Validation Data (10%) → Used for hyperparameter tuning (Enhanced ELM)
    └── Test Data (20%) → Used for evaluation (NEVER seen during training)
```

**Code Location:**
```python
# Line 31-33 in preprocessing.py
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42, shuffle=True
)
```

**Key Point:** The test data (`X_test`, `y_test`) is **separated** and **never used** during training. This ensures fair evaluation.

---

### Step 2: Model Training
**File:** `main.py` → `run_standard_forecast()` or `run_enhanced_forecast()`

```python
# Line 616-617 (Standard ELM example)
model = StandardELM(hidden_neurons=neurons)
model.fit(self.X_train, self.y_train)  # Train ONLY on training data
```

**What happens:**
- Model learns patterns from `X_train` → `y_train`
- Model has **never seen** `X_test` or `y_test` at this point

---

### Step 3: Making Predictions on Test Data
**File:** `main.py` → Line 620

```python
# Make predictions on test data
y_pred = model.predict(self.X_test)  # Predictions for test inputs
```

**What we have now:**
- `y_test` = **Actual/True values** (from the original dataset, test portion)
- `y_pred` = **Predicted values** (what the model thinks the values should be)

---

### Step 4: Inverse Transform (Convert Back to Original Scale)
**File:** `main.py` → Lines 621-622

```python
# Convert from scaled values back to original scale (°C)
pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
```

**Why:** Data was normalized/scaled during preprocessing, so we convert back to original units (°C) for meaningful comparison.

---

### Step 5: Calculate Metrics (THE COMPARISON HAPPENS HERE!)
**File:** `main.py` → Line 625
**File:** `cores/metrics.py` → `calculate_all_metrics()`

```python
# Compare predictions vs actual values
self.standard_metrics = calculate_all_metrics(y_test_original, pred_original)
```

**Inside `calculate_all_metrics()` function:**

```python
def calculate_all_metrics(y_true, y_pred):
    # y_true = actual values from test set
    # y_pred = predicted values from model
    
    # MSE: Mean Squared Error
    mse = mean_squared_error(y_true, y_pred)
    # Formula: MSE = mean((y_true - y_pred)²)
    
    # RMSE: Root Mean Squared Error
    rmse = np.sqrt(mse)
    # Formula: RMSE = √MSE
    
    # MAE: Mean Absolute Error
    mae = mean_absolute_error(y_true, y_pred)
    # Formula: MAE = mean(|y_true - y_pred|)
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape}
```

**Visual Example:**
```
Test Sample 1:
  Actual:    25.5°C
  Predicted: 24.8°C
  Error:     0.7°C
  
Test Sample 2:
  Actual:    30.2°C
  Predicted: 31.1°C
  Error:     -0.9°C
  
... (for all test samples)

Then calculate:
  MSE = mean of all (error²)
  RMSE = √MSE
  MAE = mean of all |error|
```

---

### Step 6: Calculate Accuracy (R² Score)
**File:** `main.py` → Lines 627-630

```python
# Calculate accuracy (R² score)
ss_res = np.sum((y_test_original - pred_original) ** 2)  # Sum of squared residuals
ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)  # Total sum of squares
self.standard_accuracy = 1 - (ss_res / ss_tot)  # R² = 1 - (SS_res / SS_tot)
```

**R² Score Explanation:**
- **R² = 1.0**: Perfect predictions (predictions match actual values exactly)
- **R² = 0.0**: Model performs as well as just predicting the mean
- **R² < 0.0**: Model performs worse than predicting the mean

---

## Complete Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Load Dataset (CSV file)                                  │
│    - Contains: Temperature, Humidity, Wind Speed, Heat Index│
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Split Data                                               │
│    ├── 80% Training Data (X_train, y_train)                │
│    ├── 10% Validation Data (X_val, y_val)                  │
│    └── 20% Test Data (X_test, y_test) ← NEVER USED IN TRAIN │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Train Model                                              │
│    model.fit(X_train, y_train)                              │
│    └── Model learns patterns from training data only         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Make Predictions on Test Data                           │
│    y_pred = model.predict(X_test)                           │
│    └── Model predicts heat index for test inputs            │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Compare Predictions vs Actual Values                     │
│    Actual:    y_test = [25.5, 30.2, 28.1, ...]             │
│    Predicted: y_pred = [24.8, 31.1, 27.9, ...]             │
│                                                              │
│    Calculate Errors:                                        │
│    Error = y_test - y_pred = [0.7, -0.9, 0.2, ...]         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. Calculate Metrics                                        │
│    MSE  = mean(error²) = mean([0.49, 0.81, 0.04, ...])     │
│    RMSE = √MSE                                              │
│    MAE  = mean(|error|) = mean([0.7, 0.9, 0.2, ...])       │
│    R²   = 1 - (SS_res / SS_tot)                            │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Code Locations

### Where Comparison Happens:

1. **Prediction:** `main.py` line 620
   ```python
   y_pred = model.predict(self.X_test)
   ```

2. **Inverse Transform:** `main.py` lines 621-622
   ```python
   pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
   y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
   ```

3. **Metrics Calculation:** `main.py` line 625 → `cores/metrics.py` line 4
   ```python
   self.standard_metrics = calculate_all_metrics(y_test_original, pred_original)
   ```

4. **Accuracy Calculation:** `main.py` lines 627-630
   ```python
   ss_res = np.sum((y_test_original - pred_original) ** 2)
   ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
   self.standard_accuracy = 1 - (ss_res / ss_tot)
   ```

---

## Important Points

1. **Test Data is Never Used for Training**
   - Ensures fair evaluation
   - Tests model's ability to generalize to unseen data

2. **Comparison is Element-Wise**
   - For each test sample, compare: `actual[i] vs predicted[i]`
   - Then aggregate all errors into summary metrics

3. **Lower is Better** (for RMSE, MSE, MAE)
   - Smaller errors = better model

4. **Higher is Better** (for Accuracy/R²)
   - Closer to 1.0 = better model

5. **All Metrics Use Test Data**
   - This gives you an unbiased estimate of model performance
   - Training metrics would be overly optimistic

---

## Example Calculation

Let's say we have 5 test samples:

| Sample | Actual (°C) | Predicted (°C) | Error | Error² | |Error| |
|--------|-------------|----------------|-------|--------|--------|
| 1      | 25.5        | 24.8           | 0.7   | 0.49   | 0.7    |
| 2      | 30.2        | 31.1           | -0.9  | 0.81   | 0.9    |
| 3      | 28.1        | 27.9           | 0.2   | 0.04   | 0.2    |
| 4      | 32.0        | 31.5           | 0.5   | 0.25   | 0.5    |
| 5      | 26.8        | 27.2           | -0.4  | 0.16   | 0.4    |

**Calculations:**
- **MSE** = mean([0.49, 0.81, 0.04, 0.25, 0.16]) = **0.35**
- **RMSE** = √0.35 = **0.59°C**
- **MAE** = mean([0.7, 0.9, 0.2, 0.5, 0.4]) = **0.54°C**
- **R²** = Calculated using sum of squares formula

---

## Summary

**The comparison happens by:**
1. Making predictions on test data (`X_test`)
2. Comparing each prediction to its corresponding actual value (`y_test`)
3. Calculating error for each sample
4. Aggregating errors into summary metrics (RMSE, MSE, MAE, R²)

**This ensures:**
- Fair evaluation (test data never seen during training)
- Realistic performance estimate
- Ability to compare different models objectively
