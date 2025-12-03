import numpy as np

class StandardELM:
    """
    Extreme Learning Machine (ELM) for Heat Index Forecasting.
    Implements the standard ELM algorithm with random input weights and biases.
    """

    def __init__(self, hidden_neurons=50, random_state=None):
        """
        Initialize ELM model.
        
        Args:
            hidden_neurons (int): Number of hidden nodes (L) - Step 3: User Input for ELM
            random_state (int): Random seed for reproducibility
        """
        self.hidden_neurons = int(hidden_neurons)
        self.random_state = random_state
        self.W = None  # Input weights
        self.b = None  # Biases
        self.beta = None  # Output weights

    def _activation(self, x):
        """Sigmoid activation function: f(x) = 1 / (1 + exp(-x))"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

    def fit(self, X, y):
        """
        Train the ELM model.
        
        Steps 4-6: Initialize weights, compute hidden layer, calculate output weights.
        """
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)
        n_features = X.shape[1]

        # Step 4: Initialize ELM model - Randomly assign input weights (W) and biases (b)
        rng = np.random.RandomState(self.random_state)
        self.W = rng.uniform(-1, 1, size=(n_features, self.hidden_neurons))
        self.b = rng.uniform(-0.5, 0.5, size=(self.hidden_neurons,))

        # Step 5: Compute hidden layer output - H = f(WX + b)
        H = self._activation(X.dot(self.W) + self.b)

        # Step 6: Calculate output weights - β = H†T (Moore-Penrose pseudoinverse)
        H_pinv = np.linalg.pinv(H)
        self.beta = H_pinv.dot(y)

    def predict(self, X):
        """
        Predict heat index values for new input samples.
        
        Step 7: Apply Model for Heat Index Forecasting
        Y_pred = f(WX_new + b)β
        """
        X = np.asarray(X)
        
        # Compute hidden layer output using same weights and biases
        H = self._activation(X.dot(self.W) + self.b)
        
        # Multiply hidden outputs by output weights to get predicted heat index
        y_pred = H.dot(self.beta)
        
        return y_pred.flatten()
