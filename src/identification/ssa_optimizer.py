"""
Sparrow Search Algorithm (SSA) for SVM Hyperparameter Optimization
Implements SSA optimization as used in Fan et al. 2025
Bio-inspired optimization algorithm for finding optimal SVM parameters
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Callable
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import logging


class SSAOptimizer:
    """
    Sparrow Search Algorithm optimizer for SVM hyperparameters
    Optimizes C, gamma, and kernel parameters using bio-inspired search
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize SSA optimizer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['identification']['ssa']
        self.population_size = self.config.get('population_size', 25)
        self.max_iterations = self.config.get('max_iterations', 80)
        self.producers_ratio = self.config.get('producers_ratio', 0.2)
        self.safety_threshold = self.config.get('safety_threshold', 0.6)
        
        # Search ranges
        self.search_range = self.config.get('search_range', {})
        self.c_range = self.search_range.get('C', [0.1, 100])
        self.gamma_range = self.search_range.get('gamma', [0.001, 1])
        self.kernels = self.search_range.get('kernel', ['rbf', 'linear', 'poly'])
        
        # Number of producers and scroungers
        self.num_producers = max(1, int(self.population_size * self.producers_ratio))
        self.num_scroungers = self.population_size - self.num_producers
        
        self.logger = logging.getLogger('SSA')
        
    def _initialize_population(self) -> np.ndarray:
        """
        Initialize sparrow population with random hyperparameters
        
        Returns:
            Population array [population_size, 3] (C, gamma, kernel_idx)
        """
        population = np.zeros((self.population_size, 3))
        
        # Random C values (log scale)
        population[:, 0] = np.random.uniform(
            np.log10(self.c_range[0]),
            np.log10(self.c_range[1]),
            self.population_size
        )
        population[:, 0] = 10 ** population[:, 0]
        
        # Random gamma values (log scale)
        population[:, 1] = np.random.uniform(
            np.log10(self.gamma_range[0]),
            np.log10(self.gamma_range[1]),
            self.population_size
        )
        population[:, 1] = 10 ** population[:, 1]
        
        # Random kernel indices
        population[:, 2] = np.random.randint(0, len(self.kernels), self.population_size)
        
        return population
    
    def _fitness_function(self, params: np.ndarray, X: np.ndarray, y: np.ndarray, 
                         cv_folds: int = 5) -> float:
        """
        Evaluate fitness of a parameter set using cross-validation
        
        Args:
            params: Parameters [C, gamma, kernel_idx]
            X: Training features
            y: Training labels
            cv_folds: Number of cross-validation folds
        
        Returns:
            Fitness score (CV accuracy)
        """
        C = params[0]
        gamma = params[1]
        kernel_idx = int(params[2])
        kernel = self.kernels[kernel_idx]
        
        try:
            # Create SVM with parameters
            if kernel == 'linear':
                svm = SVC(C=C, kernel=kernel, random_state=42)
            else:
                svm = SVC(C=C, gamma=gamma, kernel=kernel, random_state=42)
            
            # Evaluate with cross-validation
            scores = cross_val_score(svm, X, y, cv=cv_folds, scoring='accuracy')
            fitness = np.mean(scores)
            
        except Exception as e:
            # Return very low fitness for invalid parameters
            fitness = 0.0
            self.logger.warning(f"Invalid parameters: {e}")
        
        return fitness
    
    def _evaluate_population(self, population: np.ndarray, X: np.ndarray, 
                           y: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for entire population
        
        Args:
            population: Population array
            X: Training features
            y: Training labels
        
        Returns:
            Fitness array [population_size]
        """
        fitness_values = np.zeros(self.population_size)
        
        for i in range(self.population_size):
            fitness_values[i] = self._fitness_function(population[i], X, y)
        
        return fitness_values
    
    def _update_producers(self, population: np.ndarray, fitness: np.ndarray, 
                         iteration: int) -> np.ndarray:
        """
        Update producer sparrows (exploration phase)
        
        Args:
            population: Current population
            fitness: Fitness values
            iteration: Current iteration
        
        Returns:
            Updated producer positions
        """
        # Sort by fitness (descending)
        sorted_indices = np.argsort(fitness)[::-1]
        producers = population[sorted_indices[:self.num_producers]]
        
        # Update producers with exponential decay
        alpha = np.random.rand()
        decay_factor = np.exp(-iteration / (alpha * self.max_iterations))
        
        new_producers = np.zeros_like(producers)
        
        for i in range(self.num_producers):
            # Exploration with decay
            new_producers[i] = producers[i] * (1 + decay_factor * (np.random.rand(3) - 0.5))
            
            # Ensure within bounds
            new_producers[i, 0] = np.clip(new_producers[i, 0], self.c_range[0], self.c_range[1])
            new_producers[i, 1] = np.clip(new_producers[i, 1], self.gamma_range[0], self.gamma_range[1])
            new_producers[i, 2] = int(np.clip(new_producers[i, 2], 0, len(self.kernels) - 1))
        
        return new_producers, sorted_indices[:self.num_producers]
    
    def _update_scroungers(self, population: np.ndarray, best_position: np.ndarray, 
                          worst_position: np.ndarray) -> np.ndarray:
        """
        Update scrounger sparrows (exploitation phase)
        
        Args:
            population: Current population
            best_position: Best sparrow position
            worst_position: Worst sparrow position
        
        Returns:
            Updated scrounger positions
        """
        scroungers = population[-self.num_scroungers:]
        new_scroungers = np.zeros_like(scroungers)
        
        for i in range(self.num_scroungers):
            # Move towards best position, away from worst
            direction = best_position - worst_position
            step_size = np.random.rand() * direction
            new_scroungers[i] = scroungers[i] + step_size
            
            # Ensure within bounds
            new_scroungers[i, 0] = np.clip(new_scroungers[i, 0], self.c_range[0], self.c_range[1])
            new_scroungers[i, 1] = np.clip(new_scroungers[i, 1], self.gamma_range[0], self.gamma_range[1])
            new_scroungers[i, 2] = int(np.clip(new_scroungers[i, 2], 0, len(self.kernels) - 1))
        
        return new_scroungers
    
    def _anti_predation(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """
        Anti-predation behavior (random jumps to escape local optima)
        
        Args:
            population: Current population
            fitness: Fitness values
        
        Returns:
            Updated population after anti-predation
        """
        new_population = population.copy()
        
        for i in range(self.population_size):
            # Random sparrows perform anti-predation
            if np.random.rand() < 0.1:  # 10% chance
                # Random jump
                if fitness[i] < self.safety_threshold:
                    # Far from optimal, large jump
                    new_population[i] = self._initialize_population()[0]
                else:
                    # Near optimal, small perturbation
                    perturbation = np.random.randn(3) * 0.1
                    new_population[i] = population[i] + perturbation
                    
                    # Ensure within bounds
                    new_population[i, 0] = np.clip(new_population[i, 0], self.c_range[0], self.c_range[1])
                    new_population[i, 1] = np.clip(new_population[i, 1], self.gamma_range[0], self.gamma_range[1])
                    new_population[i, 2] = int(np.clip(new_population[i, 2], 0, len(self.kernels) - 1))
        
        return new_population
    
    def optimize(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> Dict[str, Any]:
        """
        Run SSA optimization to find best SVM hyperparameters
        
        Args:
            X: Training features [N, D]
            y: Training labels [N]
            verbose: Print progress
        
        Returns:
            Dictionary with best parameters and history
        """
        self.logger.info("Starting SSA optimization...")
        if verbose:
            print(f"SSA Optimization: Population={self.population_size}, Iterations={self.max_iterations}")
        
        # Initialize population
        population = self._initialize_population()
        
        # Track best solution
        best_fitness_history = []
        avg_fitness_history = []
        best_params = None
        best_fitness = 0.0
        
        # Optimization loop
        for iteration in range(self.max_iterations):
            # Evaluate population
            fitness = self._evaluate_population(population, X, y)
            
            # Update best solution
            max_fitness_idx = np.argmax(fitness)
            if fitness[max_fitness_idx] > best_fitness:
                best_fitness = fitness[max_fitness_idx]
                best_params = population[max_fitness_idx].copy()
            
            # Record history
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(np.mean(fitness))
            
            if verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iterations}: "
                      f"Best Fitness={best_fitness:.4f}, Avg Fitness={np.mean(fitness):.4f}")
            
            # Update producers
            new_producers, producer_indices = self._update_producers(population, fitness, iteration)
            population[producer_indices] = new_producers
            
            # Update scroungers
            best_idx = np.argmax(fitness)
            worst_idx = np.argmin(fitness)
            new_scroungers = self._update_scroungers(
                population, 
                population[best_idx], 
                population[worst_idx]
            )
            
            scrounger_indices = np.argsort(fitness)[-self.num_scroungers:]
            population[scrounger_indices] = new_scroungers
            
            # Anti-predation behavior
            population = self._anti_predation(population, fitness)
        
        # Extract best parameters
        C_best = best_params[0]
        gamma_best = best_params[1]
        kernel_best = self.kernels[int(best_params[2])]
        
        result = {
            'C': C_best,
            'gamma': gamma_best,
            'kernel': kernel_best,
            'best_fitness': best_fitness,
            'best_fitness_history': best_fitness_history,
            'avg_fitness_history': avg_fitness_history
        }
        
        if verbose:
            print(f"\nOptimization complete!")
            print(f"Best parameters: C={C_best:.4f}, gamma={gamma_best:.6f}, kernel={kernel_best}")
            print(f"Best CV accuracy: {best_fitness:.4f}")
        
        return result


# Test function
def test_ssa_optimizer():
    """Test SSA optimizer with simple dataset"""
    from sklearn.datasets import make_classification
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    # Create synthetic dataset
    X, y = make_classification(n_samples=200, n_features=20, n_classes=3, 
                               n_informative=15, random_state=42)
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize SSA optimizer
    optimizer = SSAOptimizer(config)
    
    # Run optimization
    result = optimizer.optimize(X, y, verbose=True)
    
    # Test final model
    from sklearn.model_selection import cross_val_score
    final_svm = SVC(C=result['C'], gamma=result['gamma'], kernel=result['kernel'])
    final_scores = cross_val_score(final_svm, X, y, cv=5)
    
    print(f"\nFinal model validation: {np.mean(final_scores):.4f} ± {np.std(final_scores):.4f}")


if __name__ == '__main__':
    test_ssa_optimizer()
