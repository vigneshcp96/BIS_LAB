import random


def express_genes(chromosome: list[float], bound: float = 10.0) -> tuple[float, float]:
    """
    Gene Expression step: translates a genetic sequence of length >= 2
    into functional phenotype parameters (x, y) in [-bound, bound].
    """
    mid = len(chromosome) // 2
    x_gene = sum(chromosome[:mid]) / mid
    y_gene = sum(chromosome[mid:]) / (len(chromosome) - mid)

    x = -bound + x_gene * (2 * bound)
    y = -bound + y_gene * (2 * bound)
    return x, y


def evaluate_phenotype(x: float, y: float) -> float:
    """Objective function to minimize: f(x, y) = (x - 3)^2 + (y + 2)^2 (minimum 0.0 at (3, -2))."""
    return (x - 3.0) ** 2 + (y + 2.0) ** 2


def tournament_select(pop_with_fit, rng: random.Random, k: int = 3) -> list[float]:
    contenders = rng.sample(pop_with_fit, k)
    winner = min(contenders, key=lambda item: item[1])
    return list(winner[0])


def crossover(p1: list[float], p2: list[float], rng: random.Random, rate: float):
    if rng.random() > rate:
        return list(p1), list(p2)
    c1, c2 = [], []
    for g1, g2 in zip(p1, p2):
        if rng.random() < 0.5:
            c1.append(g1)
            c2.append(g2)
        else:
            c1.append(g2)
            c2.append(g1)
    return c1, c2


def mutate(chromosome: list[float], rng: random.Random, rate: float):
    for i in range(len(chromosome)):
        if rng.random() < rate:
            # Perturb gene value within [0.0, 1.0]
            delta = rng.uniform(-0.15, 0.15)
            chromosome[i] = max(0.0, min(1.0, chromosome[i] + delta))


def gene_expression_algorithm(
    pop_size: int = 40,
    num_genes: int = 8,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.15,
    generations: int = 60,
    seed: int = 42,
):
    rng = random.Random(seed)

    # Step 3: Initialize population of random genetic sequences
    population = [[rng.random() for _ in range(num_genes)] for _ in range(pop_size)]

    def score_chrom(chrom):
        px, py = express_genes(chrom)
        return evaluate_phenotype(px, py), (px, py)

    evaluated = [(c, *score_chrom(c)) for c in population]
    best_chrom, best_fit, best_pheno = min(evaluated, key=lambda item: item[1])

    # Steps 4-9: Selection, Crossover, Mutation, Gene Expression across generations
    for gen in range(1, generations + 1):
        next_pop = [list(best_chrom)]  # Elitism

        while len(next_pop) < pop_size:
            pop_pairs = [(c, fit) for c, fit, _ in evaluated]
            parent1 = tournament_select(pop_pairs, rng)
            parent2 = tournament_select(pop_pairs, rng)

            child1, child2 = crossover(parent1, parent2, rng, crossover_rate)
            mutate(child1, rng, mutation_rate)
            mutate(child2, rng, mutation_rate)

            next_pop.append(child1)
            if len(next_pop) < pop_size:
                next_pop.append(child2)

        population = next_pop
        evaluated = [(c, *score_chrom(c)) for c in population]
        gen_best_chrom, gen_best_fit, gen_best_pheno = min(evaluated, key=lambda item: item[1])

        if gen_best_fit < best_fit:
            best_fit = gen_best_fit
            best_pheno = gen_best_pheno
            best_chrom = list(gen_best_chrom)

        if gen in (1, 15, 30, generations):
            print(
                f"Generation {gen:2d} | Best Fitness: {best_fit:.6f} "
                f"| Expressed (x, y): ({best_pheno[0]:.4f}, {best_pheno[1]:.4f})"
            )

    # Step 10: Output the best solution
    return best_pheno, best_fit, best_chrom


if __name__ == "__main__":
    best_solution, best_val, best_seq = gene_expression_algorithm()
    print("\n--- Final Result (Gene Expression Algorithm) ---")
    print(f"Best Expressed Solution (x, y): ({best_solution[0]:.6f}, {best_solution[1]:.6f})")
    print(f"Minimum Objective Value: {best_val:.6f}")
    print(f"Best Genetic Sequence: {[round(g, 3) for g in best_seq]}")