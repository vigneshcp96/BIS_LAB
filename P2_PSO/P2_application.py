import math
import random


DIMENSIONS = 10
LOWER_BOUND = -5.12
UPPER_BOUND = 5.12
MAX_EVALUATIONS = 5000
TARGET_FITNESS = 0.0001


def rastrigin(x: list[float]) -> float:
    """10-dimensional Rastrigin function to minimize (global minimum = 0 at origin)."""
    total = 0.0
    for i in range(DIMENSIONS):
        total += (x[i] ** 2) - 10.0 * math.cos(2.0 * math.pi * x[i])
    return 100.0 + total


def function_optimization(
    num_particles: int = 50,
    maximum_evaluations: int = MAX_EVALUATIONS,
    w_start: float = 0.9,
    w_end: float = 0.4,
    c1: float = 1.49445,
    c2: float = 1.49445,
    seed: int = 42,
) -> tuple[list[float], float, int]:
    """Minimize the 10-D Rastrigin function using Particle Swarm Optimization (PSO)."""
    rng = random.Random(seed)
    evaluations = 0
    best_fitness = math.inf
    best_solution: list[float] = []

    # Generate initial population (positions and velocities)
    positions = [
        [rng.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(DIMENSIONS)]
        for _ in range(num_particles)
    ]
    velocities = [
        [rng.uniform(-1.0, 1.0) for _ in range(DIMENSIONS)]
        for _ in range(num_particles)
    ]

    pbest = [list(pos) for pos in positions]
    pbest_fitness = [math.inf] * num_particles

    for idx in range(num_particles):
        if evaluations >= maximum_evaluations:
            break
        fitness = rastrigin(positions[idx])
        evaluations += 1
        pbest_fitness[idx] = fitness

        if fitness < best_fitness:
            best_fitness = fitness
            best_solution = list(positions[idx])

        if best_fitness <= TARGET_FITNESS:
            return best_solution, best_fitness, evaluations

    max_iterations = max(1, (maximum_evaluations - evaluations) // num_particles)
    iteration = 0

    while evaluations < maximum_evaluations:
        # Linearly decaying inertia weight for exploration -> exploitation
        progress = min(1.0, iteration / max_iterations)
        w = w_start - (w_start - w_end) * progress

        for idx in range(num_particles):
            x = positions[idx]
            v = velocities[idx]

            # Update particle velocity and position using PSO
            for i in range(DIMENSIONS):
                r1 = rng.random()
                r2 = rng.random()
                v[i] = (
                    w * v[i]
                    + c1 * r1 * (pbest[idx][i] - x[i])
                    + c2 * r2 * (best_solution[i] - x[i])
                )
                v[i] = max(-2.0, min(2.0, v[i]))
                x[i] = x[i] + v[i]

                # Clamp x[i] within [-5.12, 5.12]
                if x[i] < LOWER_BOUND:
                    x[i] = LOWER_BOUND
                    v[i] = 0.0
                elif x[i] > UPPER_BOUND:
                    x[i] = UPPER_BOUND
                    v[i] = 0.0

            fitness = rastrigin(x)
            evaluations += 1

            if fitness < pbest_fitness[idx]:
                pbest[idx] = list(x)
                pbest_fitness[idx] = fitness

            if fitness < best_fitness:
                best_fitness = fitness
                best_solution = list(x)

            if best_fitness <= TARGET_FITNESS:
                return best_solution, best_fitness, evaluations

            if evaluations >= maximum_evaluations:
                break

        iteration += 1

    return best_solution, best_fitness, evaluations


if __name__ == "__main__":
    best_solution, best_fitness, evaluations = function_optimization()
    formatted_solution = [round(val, 6) for val in best_solution]
    print(f"Evaluations used: {evaluations} / {MAX_EVALUATIONS}")
    print(f"Best Fitness (Rastrigin): {best_fitness:.6f}")
    print(f"Best Solution (10-D): {formatted_solution}")
