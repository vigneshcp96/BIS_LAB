import random


def fitness(x: float) -> float:
    """Objective function to maximize: f(x) = -x^2 + 5x + 10."""
    return -(x**2) + (5 * x) + 10


def select_best_of_random_3(population: list[float], scores: list[float], rng: random.Random) -> float:
    """Tournament selection of size 3: picks 3 random individuals and returns the one with highest fitness."""
    indices = rng.sample(range(len(population)), 3)
    best_idx = max(indices, key=lambda idx: scores[idx])
    return population[best_idx]


def small_random_noise(rng: random.Random) -> float:
    """Small random perturbation applied during mutation."""
    return rng.uniform(-0.1, 0.1)


def genetic_algorithm(
    pop_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.05,
    seed: int = 42,
):
    rng = random.Random(seed)

    # Population = ARRAY of POP_SIZE random numbers between -10 and 10
    population = [rng.uniform(-10.0, 10.0) for _ in range(pop_size)]

    for _ in range(generations):
        scores = [fitness(x) for x in population]
        new_population = []

        while len(new_population) < pop_size:
            parent1 = select_best_of_random_3(population, scores, rng)
            parent2 = select_best_of_random_3(population, scores, rng)

            # Crossover via averaging parents
            avg = (parent1 + parent2) / 2.0
            child1 = avg
            child2 = avg

            # Mutation
            if rng.random() < mutation_rate:
                child1 += small_random_noise(rng)
            if rng.random() < mutation_rate:
                child2 += small_random_noise(rng)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    # Best Solution: MAX(population BASED ON fitness)
    best_x = max(population, key=fitness)
    max_fitness = fitness(best_x)
    return best_x, max_fitness


if __name__ == "__main__":
    best_solution, best_fitness = genetic_algorithm()
    print(f"Best Solution (x-value): {best_solution:.4f}")
    print(f"Max Fitness: {best_fitness:.4f}")