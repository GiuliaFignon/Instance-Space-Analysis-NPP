from Path.Solver.genetic_heuristic_solver import GeneticHeuristic
from Path.Instance.instance import Instance
from Path.Solver.genetic_solver import Genetic
from Path.Solver.solver import GlobalSolver


# Seed setting
seed = 0

# Network definition
n_commodities = 90
n_paths = 90
PARTIAL = True


# instance generation
npp = Instance(n_paths=n_paths, n_commodities=n_commodities, partial=PARTIAL)
npp.show()

# Gurobi exact solver
solver = GlobalSolver(npp, verbose=False, time_limit=30)
solver.solve()


# GA hyperparameter definition
POPULATION = 128
OFF_SIZE = int(POPULATION / 2)
ITERATIONS = 10000
MUTATION_RATE = 0.02
RECOMBINATION_SIZE = int(n_paths / 2)

# GA
g = Genetic(npp, pop_size=POPULATION, offs_size=OFF_SIZE, mutation_rate=MUTATION_RATE, recombination_size=RECOMBINATION_SIZE, verbose=False, seed=seed)
g.run(ITERATIONS)

# GA+PL
HEURISTIC_EVERY = 10
genetic_h = GeneticHeuristic(npp, pop_size=POPULATION, offs_size=OFF_SIZE, mutation_rate=MUTATION_RATE, recombination_size=RECOMBINATION_SIZE, heuristic_every=HEURISTIC_EVERY,
                             verbose=False, seed=seed)
genetic_h.run(ITERATIONS)


print(g.time, genetic_h.time, solver.time)
print(g.best_val, genetic_h.best_val, solver.obj)

