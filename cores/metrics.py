import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_all_metrics(y_true, y_pred):
    """
    Compare predicted values against actual values to calculate error metrics.
    
    Args:
        y_true: Actual/true values from test set (ground truth)
        y_pred: Predicted values from the model
    
    Returns:
        Dictionary with MSE, RMSE, MAE, MAPE metrics
    
    How it works:
        1. For each sample: error = y_true[i] - y_pred[i]
        2. MSE = mean of all (error²)
        3. RMSE = √MSE
        4. MAE = mean of all |error|
        5. MAPE = mean of |error / y_true| * 100
    """
    y_true = np.asarray(y_true).flatten()  # Actual values
    y_pred = np.asarray(y_pred).flatten()  # Predicted values
    
    # Mean Squared Error: average of squared differences
    mse = mean_squared_error(y_true, y_pred)
    
    # Root Mean Squared Error: square root of MSE
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error: average of absolute differences
    mae = mean_absolute_error(y_true, y_pred)
    
    # Mean Absolute Percentage Error: percentage error
    # avoid divide by zero
    mape = np.mean(np.abs((y_true - y_pred) / np.where(np.abs(y_true) < 1e-8, 1e-8, y_true))) * 100.0
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }
