import random


def objective_function(x: float) -> float:
    """Objective function to minimize: f(x) = x^2 + 10."""
    return (x**2) + 10.0


def pso(
    num_particles: int = 10,
    max_iterations: int = 100,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    lower_bound: float = -10.0,
    upper_bound: float = 20.0,
    seed: int = 42,
):
    rng = random.Random(seed)

    # Initialize positions and velocities for each particle
    positions = [rng.uniform(lower_bound, upper_bound) for _ in range(num_particles)]
    velocities = [rng.uniform(-1.0, 1.0) for _ in range(num_particles)]

    # Personal best positions and fitness scores
    pbest = list(positions)
    pbest_fitness = [objective_function(x) for x in positions]

    # Global best position and fitness score
    best_idx = min(range(num_particles), key=lambda i: pbest_fitness[i])
    gbest = pbest[best_idx]
    gbest_fitness = pbest_fitness[best_idx]

    # Iterative optimization loop
    for _ in range(max_iterations):
        for i in range(num_particles):
            r1 = rng.random()
            r2 = rng.random()

            # Update velocity and position
            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest[i] - positions[i])
                + c2 * r2 * (gbest - positions[i])
            )
            positions[i] = positions[i] + velocities[i]

            # Clamp position to search bounds
            positions[i] = max(lower_bound, min(upper_bound, positions[i]))

            current_fitness = objective_function(positions[i])

            # Update personal best
            if current_fitness < pbest_fitness[i]:
                pbest[i] = positions[i]
                pbest_fitness[i] = current_fitness

                # Update global best
                if current_fitness < gbest_fitness:
                    gbest = positions[i]
                    gbest_fitness = current_fitness

    return gbest, gbest_fitness


if __name__ == "__main__":
    num_particles = 10
    max_iterations = 100
    w = 0.7
    c1 = 1.5
    c2 = 1.5
    lower_bound = -10
    upper_bound = 20

    best_pos, best_fit = pso(
        num_particles=num_particles,
        max_iterations=max_iterations,
        w=w,
        c1=c1,
        c2=c2,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )

    print(f"num_particles = {num_particles}")
    print(f"max_iterations = {max_iterations}")
    print(f"w = {w}")
    print(f"c1 = {c1}")
    print(f"c2 = {c2}")
    print(f"Lower bound = {lower_bound}")
    print(f"Upper bound = {upper_bound}")
    print(f"Best position: {best_pos}")
    print(f"Best fitness: {best_fit}")