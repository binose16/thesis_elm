import numpy as np
from sklearn.metrics import mean_squared_error
from .standard_elm import StandardELM

class EnhancedELM:
    """
    Enhanced Extreme Learning Machine (ELM) for Heat Index Forecasting
    Using Genetic Algorithm (GA) & Adaptive Chaotic Particle Swarm Optimization (ACPSO)
    
    Implements multilayer ELM with:
    - GA for optimizing hidden neuron count (using single-layer ELM for fitness)
    - ACPSO for optimizing input weights and biases
    """

    def __init__(self, hidden_neurons=50, num_layers=2, random_state=None):
        """
        Initialize Enhanced ELM model.
        
        Args:
            hidden_neurons (int): Number of hidden neurons per layer (from GA optimization)
            num_layers (int): Number of hidden layers (L)
            random_state (int): Random seed for reproducibility
        """
        self.hidden_neurons = int(hidden_neurons)
        self.num_layers = int(num_layers)
        self.random_state = random_state
        
        # Multilayer structure: W_l, b_l for each layer l
        self.W_layers = []  # List of weight matrices [W1, W2, ..., WL]
        self.b_layers = []  # List of bias vectors [b1, b2, ..., bL]
        self.beta = None    # Output weights

    def _activation(self, x):
        """Sigmoid activation function: f(x) = 1 / (1 + exp(-x))"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

    def _logistic_chaotic_map(self, x, r=4.0):
        """
        Logistic chaotic map for ACPSO initialization.
        x_{n+1} = r * x_n * (1 - x_n)
        """
        return r * x * (1 - x)

    def _initialize_chaotic_particles(self, n_particles, dim, x_min=-1, x_max=1):
        """
        Step 5: Initialize particle population using chaotic maps for diversity.
        """
        rng = np.random.RandomState(self.random_state)
        particles = []
        
        # Initialize with different chaotic sequences for each particle
        for i in range(n_particles):
            # Start with different initial value for each particle
            x_chaos = rng.uniform(0.1, 0.9)
            
            # Generate chaotic sequence
            for _ in range(10):  # Iterate chaotic map a few times
                x_chaos = self._logistic_chaotic_map(x_chaos)
            
            # Map to desired range and add small random variation
            base_value = x_min + (x_max - x_min) * x_chaos
            particle = base_value + rng.uniform(-0.2, 0.2, size=dim)
            particles.append(particle)
        
        return np.array(particles)

    def _acpso_optimize_weights_biases(self, X, y, n_particles=10, max_iter=20):
        """
        Step 5: Optimize Input Weights and Biases Using Adaptive Chaotic Particle Swarm Optimization (ACPSO)
        
        Encode input weights and biases as particles
        Initialize particle population using chaotic maps for diversity
        Update particles using adaptive inertia weight and velocity formulas
        Select optimal weights and biases based on minimized training error
        """
        n_samples, n_features = X.shape
        
        # Step 4: Build Multilayer ELM with GA-Optimized Hidden Neurons
        # Determine dimensions for each layer (same neurons per layer)
        layer_dims = [n_features] + [self.hidden_neurons] * self.num_layers
        
        # Total dimension: sum of all weights and biases
        total_dim = sum(layer_dims[i] * layer_dims[i+1] + layer_dims[i+1] 
                       for i in range(len(layer_dims) - 1))
        
        # Reduce dimensions if too large to prevent crashes
        if total_dim > 10000:
            # Use fewer particles and iterations for large problems
            n_particles = max(5, n_particles // 2)
            max_iter = max(10, max_iter // 2)
        
        # ACPSO parameters
        w_max = 0.9
        w_min = 0.4
        c1 = 2.0  # Cognitive coefficient
        c2 = 2.0  # Social coefficient
        
        # Initialize particles using chaotic maps
        particles = self._initialize_chaotic_particles(n_particles, total_dim, -1, 1)
        velocities = np.random.uniform(-0.3, 0.3, size=(n_particles, total_dim))
        
        # Initialize personal best and global best
        pbest_positions = particles.copy()
        pbest_fitness = np.full(n_particles, np.inf)
        gbest_position = None
        gbest_fitness = np.inf
        
        # Fitness function
        def evaluate_fitness(particle):
            """Evaluate fitness: training error (MSE)"""
            try:
                # Decode particle to weights and biases
                W_layers, b_layers = self._decode_particle(particle, layer_dims)
                
                # Step 6: Compute Hidden Layer Output (Multilayer ELM)
                # For the first hidden layer: H1 = f(W1·X + b1)
                H = self._activation(X.dot(W_layers[0]) + b_layers[0])
                
                # For each subsequent layer (l = 2, 3, ..., L): Hl = f(Wl·Hl-1 + bl)
                for l in range(1, self.num_layers):
                    H = self._activation(H.dot(W_layers[l]) + b_layers[l])
                
                # Step 7: Calculate Output Weights using Moore-Penrose pseudoinverse
                H_pinv = np.linalg.pinv(H)
                beta = H_pinv.dot(y.reshape(-1, 1))
                
                # Compute predictions and MSE
                y_pred = H.dot(beta).flatten()
                mse = mean_squared_error(y.flatten(), y_pred)
                return mse
            except Exception:
                return np.inf
        
        # Initial evaluation
        for i in range(n_particles):
            fitness = evaluate_fitness(particles[i])
            pbest_fitness[i] = fitness
            if fitness < gbest_fitness:
                gbest_fitness = fitness
                gbest_position = particles[i].copy()
        
        # ACPSO main loop
        for iter in range(max_iter):
            # Adaptive inertia weight: w = w_max - (w_max - w_min) * iter / max_iter
            w = w_max - (w_max - w_min) * iter / max_iter
            
            for i in range(n_particles):
                # Update velocity: v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
                r1 = np.random.rand(total_dim)
                r2 = np.random.rand(total_dim)
                velocities[i] = (w * velocities[i] + 
                                c1 * r1 * (pbest_positions[i] - particles[i]) +
                                c2 * r2 * (gbest_position - particles[i]))
                
                # Limit velocity to prevent explosion
                velocities[i] = np.clip(velocities[i], -1.0, 1.0)
                
                # Update position: x = x + v
                particles[i] = particles[i] + velocities[i]
                
                # Clamp to bounds
                particles[i] = np.clip(particles[i], -1, 1)
                
                # Evaluate fitness
                fitness = evaluate_fitness(particles[i])
                
                # Update personal best
                if fitness < pbest_fitness[i]:
                    pbest_fitness[i] = fitness
                    pbest_positions[i] = particles[i].copy()
                    
                    # Update global best
                    if fitness < gbest_fitness:
                        gbest_fitness = fitness
                        gbest_position = particles[i].copy()
        
        # Decode best particle to weights and biases
        self.W_layers, self.b_layers = self._decode_particle(gbest_position, layer_dims)
        
        # Step 6: Compute final hidden layer outputs
        H = self._activation(X.dot(self.W_layers[0]) + self.b_layers[0])
        for l in range(1, self.num_layers):
            H = self._activation(H.dot(self.W_layers[l]) + self.b_layers[l])
        
        # Step 7: Calculate final output weights
        H_pinv = np.linalg.pinv(H)
        self.beta = H_pinv.dot(y.reshape(-1, 1))

    def _decode_particle(self, particle, layer_dims):
        """
        Decode particle vector to weight matrices and bias vectors for all layers.
        """
        W_layers = []
        b_layers = []
        idx = 0
        
        for l in range(len(layer_dims) - 1):
            n_input = layer_dims[l]
            n_output = layer_dims[l + 1]
            
            # Extract weights
            n_weights = n_input * n_output
            W_flat = particle[idx:idx + n_weights]
            W = W_flat.reshape(n_input, n_output)
            W_layers.append(W)
            idx += n_weights
            
            # Extract biases
            b = particle[idx:idx + n_output]
            b_layers.append(b)
            idx += n_output
        
        return W_layers, b_layers

    def ga_optimize_hidden_neurons(self, X_train, y_train, X_val, y_val,
                                   min_hidden=1, max_hidden=1000,
                                   pop_size=12, generations=8, mutation_rate=0.2, random_state=None):
        """
        Step 3: Determine Optimal Hidden Neurons Using Genetic Algorithm (GA) on Single-Layer ELM
        
        Allow user to input minimum and maximum range of hidden neurons
        Encode the number of hidden neurons as chromosomes
        Initialize a population of candidate solutions randomly
        Apply GA operators: selection, crossover, mutation
        Evaluate fitness using training error of a single-layer ELM (not multilayer)
        Select the best number of hidden neurons for the network
        """
        rng = np.random.RandomState(random_state if random_state is not None else self.random_state)

        # Initialize population (integers) - encode as chromosomes
        population = [rng.randint(min_hidden, max_hidden + 1) for _ in range(pop_size)]

        def fitness(n_hidden):
            """
            Evaluate fitness based on training error using SINGLE-LAYER ELM
            (Step 3: Evaluate fitness using training error of a single-layer ELM)
            """
            try:
                # Use StandardELM (single-layer) for fitness evaluation
                model = StandardELM(hidden_neurons=n_hidden, random_state=42)
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                return mean_squared_error(y_val, preds)
            except Exception:
                return np.inf

        # GA main loop
        for gen in range(generations):
            # Evaluate fitness
            scored = [(n, fitness(n)) for n in population]
            scored.sort(key=lambda x: x[1])  # Lower MSE is better
            
            # Selection: keep top 40%
            keep_n = max(2, int(len(scored) * 0.4))
            parents = [n for n, _ in scored[:keep_n]]
            
            # Crossover and Mutation: produce children
            children = parents.copy()
            while len(children) < pop_size:
                # Selection: choose two parents
                a, b = rng.choice(parents, size=2, replace=True)
                
                # Crossover: average and round
                child = int(round((a + b) / 2.0))
                
                # Mutation
                if rng.rand() < mutation_rate:
                    mutation_range = max(1, (max_hidden - min_hidden) // 10)
                    child += rng.randint(-mutation_range, mutation_range + 1)
                    child = max(min_hidden, min(max_hidden, child))
                
                children.append(child)
            
            population = children

        # Final evaluation and selection
        final = [(n, fitness(n)) for n in population]
        final.sort(key=lambda x: x[1])
        best_n = final[0][0]
        
        return int(best_n)

    def fit(self, X, y):
        """
        Train the Enhanced ELM model.
        
        Steps 4-7: Build multilayer, ACPSO optimization, compute hidden layers, calculate output weights.
        """
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)
        
        # Step 4: Build Multilayer ELM with GA-Optimized Hidden Neurons
        # (hidden_neurons already set from GA optimization)
        
        # Step 5: Optimize Input Weights and Biases Using ACPSO
        self._acpso_optimize_weights_biases(X, y)

    def predict(self, X):
        """
        Step 8: Predict Output
        
        Compute predictions:
        Y_pred = f(W1·X+b1) ... f(WL·HL-1+bL) · β
        """
        X = np.asarray(X)
        
        # Step 6: Compute hidden layer outputs through all layers
        # For the first hidden layer: H1 = f(W1·X + b1)
        H = self._activation(X.dot(self.W_layers[0]) + self.b_layers[0])
        
        # For each subsequent layer (l = 2, 3, ..., L): Hl = f(Wl·Hl-1 + bl)
        for l in range(1, self.num_layers):
            H = self._activation(H.dot(self.W_layers[l]) + self.b_layers[l])
        
        # Multiply final hidden layer output by output weights
        y_pred = H.dot(self.beta)
        
        return y_pred.flatten()
