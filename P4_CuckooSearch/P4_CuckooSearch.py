import math
import random


def objective_function(x: float) -> float:
    """Objective function to minimize."""
    return x * math.sin(x) - 1.0


def levy_flight(rng: random.Random, beta: float = 1.5) -> float:
    num_sigma = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
    )
    sigma_u = num_sigma ** (1.0 / beta)
    u = rng.gauss(0.0, sigma_u)
    v = rng.gauss(0.0, 1.0)
    step = u / (abs(v) ** (1.0 / beta))
    return 0.01 * step


def cuckoo_search(
    n: int = 25,
    pa: float = 0.25,
    max_iterations: int = 100,
    lower_bound: float = 0.0,
    upper_bound: float = 6.5,
    seed: int = 42,
):
    rng = random.Random(seed)

    nests = [rng.uniform(lower_bound, upper_bound) for _ in range(n)]
    fitness = [objective_function(x) for x in nests]

    best_idx = min(range(n), key=lambda i: fitness[i])
    best_x = nests[best_idx]
    best_f = fitness[best_idx]

    for _ in range(max_iterations):
        i = rng.randrange(n)
        step_size = levy_flight(rng)
        new_x = nests[i] + step_size * (nests[i] - best_x)
        new_x = max(lower_bound, min(upper_bound, new_x))
        new_f = objective_function(new_x)

        j = rng.randrange(n)
        if new_f < fitness[j]:
            nests[j] = new_x
            fitness[j] = new_f

        num_abandoned = max(1, int(pa * n))
        ranked_indices = sorted(range(n), key=lambda idx: fitness[idx], reverse=True)

        for idx in ranked_indices[:num_abandoned]:
            if nests[idx] != best_x:
                r = rng.random()
                r1 = rng.randrange(n)
                r2 = rng.randrange(n)
                nests[idx] = nests[idx] + r * (nests[r1] - nests[r2])
                nests[idx] = max(lower_bound, min(upper_bound, nests[idx]))
                fitness[idx] = objective_function(nests[idx])

        current_best_idx = min(range(n), key=lambda idx: fitness[idx])
        if fitness[current_best_idx] < best_f:
            best_f = fitness[current_best_idx]
            best_x = nests[current_best_idx]

    return best_x, best_f


if __name__ == "__main__":
    best_solution, best_objective = cuckoo_search()
    print("Output:")
    print(f"Best decision variable found: {best_solution:.5f}")
    print(f"Best objective value (fitness): {best_objective:.6f}")