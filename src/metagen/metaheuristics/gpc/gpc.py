"""
    Giza Pyramids Construction (GPC) Algorithm
    Author : Sasan Harifi
    Paper : Giza Pyramids Construction: an ancient-inspired metaheuristic algorithm for optimization
    DOI : http://dx.doi.org/10.1007/s12065-020-00451-3
    Copyright (c) 2020, All rights reserved.
    Please read the "license.txt" for license terms.
    Code Publisher: http://www.harifi.com
"""
from metagen.framework import Domain, Solution
from metagen.metaheuristics.base import Metaheuristic
from metagen.metaheuristics.tools import random_exploration
from typing import List, Tuple, Callable, Optional
from copy import deepcopy
import numpy as np

class GPC(Metaheuristic):
    """
    Giza Pyramids Construction (GPC) Algorithm.

    :param domain: The search domain that defines the solution space
    :type domain: Domain
    :param fitness_function: The fitness function used to evaluate solutions
    :type fitness_function: Callable[[Solution], float]
    :param population_size: The size of the population to maintain, defaults to 20
    :type population_size: int, optional
    :param max_iterations: The maximum number of iterations to run, defaults to 100
    :type max_iterations: int, optional
    :param gravity: Gravity parameter (G), defaults to 9.8
    :type gravity: float, optional
    :param theta: Angle of Ramp (Tetha), defaults to 14
    :type theta: float, optional
    :param friction_min: Minimum Friction (MuMin), defaults to 1
    :type friction_min: float, optional
    :param friction_max: Maximum Friction (MuMax), defaults to 10
    :type friction_max: float, optional
    :param substitution_probability: Substitution Probability (pSS), defaults to 0.5
    :type substitution_probability: float, optional
    :param distributed: Whether to use distributed computation, defaults to False
    :type distributed: bool, optional
    :param log_dir: Directory for logging, defaults to "logs/GPC"
    :type log_dir: str, optional
    """
    def __init__(self, domain: Domain, fitness_function: Callable[[Solution], float], 
                 population_size: int = 20, max_iterations: int = 100,
                 gravity: float = 9.8, theta: float = 14,
                 friction_min: float = 1, friction_max: float = 10,
                 substitution_probability: float = 0.5,
                 distributed: bool = False, log_dir: str = "logs/GPC") -> None:
        
        super().__init__(domain, fitness_function, population_size, distributed=distributed, log_dir=log_dir)
        self.max_iterations = max_iterations
        self.gravity = gravity
        self.theta = theta
        self.friction_min = friction_min
        self.friction_max = friction_max
        self.substitution_probability = substitution_probability

    def initialize(self, num_solutions=10) -> Tuple[List[Solution], Solution]:
        """
        Initialize a population of random solutions.
        """
        current_solutions, best_solution = random_exploration(self.domain, self.fitness_function, num_solutions)
        return current_solutions, best_solution

    def _get_vector_from_solution(self, solution: Solution) -> np.ndarray:
        """
        Extracts numerical values from a solution into a numpy array.
        """
        values = []
        for key in sorted(solution.get_variables().keys()):
            # Use __getitem__ (solution[key]) to get the raw value, 
            # as get(key) returns the BaseType object.
            val = solution[key]
            if isinstance(val, (int, float)):
                values.append(val)
            # Note: Handling other types might be needed for a generic implementation,
            # but GPC is primarily for continuous optimization.
        return np.array(values)

    def _update_solution_from_vector(self, solution: Solution, vector: np.ndarray) -> None:
        """
        Updates a solution's values from a numpy array.
        """
        keys = sorted(solution.get_variables().keys())
        for i, key in enumerate(keys):
             # Ensure we don't go out of bounds if vector size mismatches (shouldn't happen if logic is correct)
            if i < len(vector):
                # We need to respect the bounds defined in the domain
                definition = solution.get_definition().get(key)
                # Check bounds manually or rely on solution.set to handle it? 
                # Solution.set checks validity but might raise error if out of bounds.
                # The original algorithm has apply_bounds.
                
                # Let's get min/max from definition if possible
                # Assuming IntegerDefinition or RealDefinition
                # We can use the check_value method or access attributes if we cast.
                # For now, we'll just try to set it. The original algo applies bounds.
                
                # To properly apply bounds, we need to know them.
                # Let's inspect the definition type.
                attr = definition.get_attributes()
                # attr is a tuple. For Real: (R, min, max, step)
                # For Int: (I, min, max, step)
                
                val = vector[i]
                
                if attr[0] == 'R' or attr[0] == 'I':
                     min_val = attr[1]
                     max_val = attr[2]
                     val = max(min_val, min(val, max_val))
                     
                     if attr[0] == 'I':
                         val = int(round(val))
                
                solution.set(key, val)

    def iterate(self, solutions: List[Solution]) -> Tuple[List[Solution], Solution]:
        """
        Execute one iteration of the GPC algorithm.
        """
        # Ensure we have a best solution
        if self.best_solution is None:
             self.best_solution = min(solutions, key=lambda s: s.get_fitness())

        best_worker = deepcopy(self.best_solution)
        
        # We need min/max for epsilon calculation. 
        # Assuming all variables have same range or we calculate per variable.
        # The original code uses varmin/varmax which seems global or per variable.
        # Here we have a domain with potentially different bounds per variable.
        
        # Let's construct varmin and varmax vectors
        varmin_list = []
        varmax_list = []
        keys = sorted(solutions[0].get_variables().keys())
        for key in keys:
            definition = solutions[0].get_definition().get(key)
            attr = definition.get_attributes()
            if attr[0] == 'R' or attr[0] == 'I':
                varmin_list.append(attr[1])
                varmax_list.append(attr[2])
            else:
                # Fallback for non-numeric types if any (though GPC is for numeric)
                varmin_list.append(0)
                varmax_list.append(1)
        
        varmin = np.array(varmin_list)
        varmax = np.array(varmax_list)
        nvar = len(varmin)

        updated_solutions = []

        for i in range(len(solutions)):
            worker = solutions[i]
            worker_pos = self._get_vector_from_solution(worker)
            
            V0 = np.random.rand(1) # Initial Velocity
            temp_rand = np.random.rand(1) # Temp Random Number
            Mu = self.friction_min + (self.friction_max - self.friction_min) * temp_rand[0] # Friction
            
            # Stone Destination
            # d = (V0^2) / (2G * (sin(theta) + mu * cos(theta)))
            denom = (2 * self.gravity) * (np.sin(np.deg2rad(self.theta)) + (Mu * np.cos(np.deg2rad(self.theta))))
            if denom == 0: denom = 1e-10 # Avoid division by zero
            d = (V0[0]**2) / denom
            
            # Worker Movement
            # x = (V0^2) / (2G * sin(theta))
            denom_x = (2 * self.gravity) * (np.sin(np.deg2rad(self.theta)))
            if denom_x == 0: denom_x = 1e-10
            x = (V0[0]**2) / denom_x
            
            # Epsilon
            # epsilon = uniform(-(max-min)/2, (max-min)/2)
            epsilon = np.random.uniform(-((varmax - varmin) / 2), ((varmax - varmin) / 2), nvar)
            
            # New Position
            # new_position = (position + d) + (x * epsilon)
            # Note: The original code had a commented out line with multiplication instead of addition for d.
            # The active line is: new_position = apply_bounds((pop[i].position + d) + (x * epsilon), varmin, varmax)
            # Wait, looking at the provided code:
            # new_position = apply_bounds((pop[i].position + d) + (x * epsilon), varmin, varmax) 
            # But wait, d is a scalar (distance), position is vector. Adding scalar to vector adds to all components?
            # Yes, in numpy it broadcasts.
            
            new_pos_vector = (worker_pos + d) + (x * epsilon)
            
            # Substitution
            # z[k] = new_position[k] where rand <= pSS
            z = np.copy(worker_pos)
            k_indices = np.where(np.random.rand(nvar) <= self.substitution_probability)[0]
            # Ensure at least one change? The original code does:
            # k = np.append(k, np.random.randint(0, nvar))
            # This ensures at least one dimension is updated from new_position? 
            # Or it picks a random index to ALWAYS update?
            # "k = np.append(k, np.random.randint(0, nvar))" appends a random index.
            # If that index was already in k, it's redundant but fine.
            
            extra_idx = np.random.randint(0, nvar)
            if extra_idx not in k_indices:
                k_indices = np.append(k_indices, extra_idx)
                
            z[k_indices] = new_pos_vector[k_indices]
            
            # Create new solution candidate
            new_sol = deepcopy(worker) # Copy structure
            self._update_solution_from_vector(new_sol, z)
            
            # Evaluate
            new_sol.evaluate(self.fitness_function)
            
            # Selection
            if new_sol.get_fitness() <= worker.get_fitness():
                updated_solutions.append(new_sol)
                if new_sol.get_fitness() <= best_worker.get_fitness():
                    best_worker = deepcopy(new_sol)
            else:
                updated_solutions.append(worker)
                
        return updated_solutions, best_worker

    def stopping_criterion(self) -> bool:
        return self.current_iteration >= self.max_iterations
