import pytest
import numpy as np
from metagen.framework import Domain, Solution
from metagen.metaheuristics import GPC

def sphere_function(solution: Solution) -> float:
    """
    Sphere function: f(x) = sum(x_i^2)
    Global minimum at x = 0 with f(x) = 0
    """
    values = []
    for key in solution.get_variables().keys():
        values.append(solution.get(key))
    return sum(np.array(values)**2)

def test_gpc_initialization():
    domain = Domain()
    domain.define_real("x", -5.12, 5.12)
    domain.define_real("y", -5.12, 5.12)
    
    gpc = GPC(domain, sphere_function, population_size=10, max_iterations=5)
    assert gpc.population_size == 10
    assert gpc.max_iterations == 5
    assert gpc.gravity == 9.8

def test_gpc_optimization():
    domain = Domain()
    domain.define_real("x", -5.12, 5.12)
    domain.define_real("y", -5.12, 5.12)
    domain.define_real("z", -5.12, 5.12)
    
    # Use a small number of iterations for unit testing
    gpc = GPC(domain, sphere_function, population_size=20, max_iterations=50)
    
    best_solution = gpc.run()
    
    assert best_solution is not None
    assert best_solution.get_fitness() < 1.0 # Should converge close to 0
    
    print(f"Best fitness: {best_solution.get_fitness()}")
    print(f"Best solution: {best_solution}")

if __name__ == "__main__":
    test_gpc_optimization()
