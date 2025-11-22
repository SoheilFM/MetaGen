import numpy as np
import matplotlib.pyplot as plt
from metagen.framework import Domain, Solution
from metagen.metaheuristics import GPC, RandomSearch
import time

def sphere(solution: Solution) -> float:
    values = []
    for key in sorted(solution.get_variables().keys()):
        values.append(solution[key])
    values = np.array(values)
    return np.sum(values**2)

def rastrigin(solution: Solution) -> float:
    values = []
    for key in sorted(solution.get_variables().keys()):
        values.append(solution[key])
    values = np.array(values)
    A = 10
    n = len(values)
    return A * n + np.sum(values**2 - A * np.cos(2 * np.pi * values))

def run_benchmark():
    # Setup Domain
    domain = Domain()
    for i in range(30):
        domain.define_real(f"x{i}", -5.12, 5.12)

    # Parameters
    pop_size = 20
    max_iter = 100
    
    print(f"Benchmarking on Sphere Function (30 dims), Pop: {pop_size}, Iter: {max_iter}")
    
    # GPC
    print("Running GPC...")
    start_time = time.time()
    gpc = GPC(domain, sphere, population_size=pop_size, max_iterations=max_iter)
    gpc_sol = gpc.run()
    gpc_time = time.time() - start_time
    print(f"GPC Best Fitness: {gpc_sol.get_fitness():.6f}, Time: {gpc_time:.4f}s")
    
    # Random Search
    print("Running Random Search...")
    start_time = time.time()
    rs = RandomSearch(domain, sphere, population_size=pop_size, max_iterations=max_iter)
    rs_sol = rs.run()
    rs_time = time.time() - start_time
    print(f"RS Best Fitness: {rs_sol.get_fitness():.6f}, Time: {rs_time:.4f}s")
    
    print("-" * 30)
    
    print(f"Benchmarking on Rastrigin Function (30 dims), Pop: {pop_size}, Iter: {max_iter}")
    
    # GPC
    print("Running GPC...")
    start_time = time.time()
    gpc = GPC(domain, rastrigin, population_size=pop_size, max_iterations=max_iter)
    gpc_sol = gpc.run()
    gpc_time = time.time() - start_time
    print(f"GPC Best Fitness: {gpc_sol.get_fitness():.6f}, Time: {gpc_time:.4f}s")
    
    # Random Search
    print("Running Random Search...")
    start_time = time.time()
    rs = RandomSearch(domain, rastrigin, population_size=pop_size, max_iterations=max_iter)
    rs_sol = rs.run()
    rs_time = time.time() - start_time
    print(f"RS Best Fitness: {rs_sol.get_fitness():.6f}, Time: {rs_time:.4f}s")

if __name__ == "__main__":
    run_benchmark()
