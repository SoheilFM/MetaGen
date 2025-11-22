import os
import numpy as np
import tensorflow as tf
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from metagen.framework import Domain, Solution
from metagen.metaheuristics import GPC

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Generate synthetic data
X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, n_classes=2, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

def build_model(learning_rate, dropout, neurons_l1, neurons_l2):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(neurons_l1, activation='relu', input_shape=(X_train.shape[1],)),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(neurons_l2, activation='relu'),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

def fitness_function(solution: Solution) -> float:
    # Extract hyperparameters
    # Use solution[key] to get the raw value
    lr = solution["learning_rate"]
    dropout = solution["dropout"]
    neurons_l1 = solution["neurons_l1"]
    neurons_l2 = solution["neurons_l2"]
    batch_size = solution["batch_size"]
    
    # Build model
    model = build_model(lr, dropout, neurons_l1, neurons_l2)
    
    # Train
    # Use a small number of epochs for speed in this example
    history = model.fit(X_train, y_train, 
                        epochs=5, 
                        batch_size=batch_size, 
                        validation_data=(X_val, y_val),
                        verbose=0)
    
    # Return validation loss (minimize)
    val_loss = history.history['val_loss'][-1]
    return val_loss

def main():
    print("Setting up GPC for Neural Network Hyperparameter Optimization...")
    
    # Define Domain
    domain = Domain()
    domain.define_real("learning_rate", 1e-4, 1e-2)
    domain.define_real("dropout", 0.0, 0.5)
    domain.define_integer("neurons_l1", 16, 128)
    domain.define_integer("neurons_l2", 16, 128)
    domain.define_integer("batch_size", 16, 128)
    
    # Initialize GPC
    # Population size and iterations kept small for demonstration
    gpc = GPC(domain, fitness_function, population_size=10, max_iterations=10)
    
    print("Starting optimization...")
    best_solution = gpc.run()
    
    print("\nOptimization Complete!")
    print(f"Best Fitness (Val Loss): {best_solution.get_fitness():.4f}")
    print("Best Hyperparameters:")
    for key in sorted(best_solution.get_variables().keys()):
        print(f"  {key}: {best_solution[key]}")

if __name__ == "__main__":
    main()
