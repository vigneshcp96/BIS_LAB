import math
import random


def calculate_distance_matrix(cities: list[tuple[float, float]]) -> list[list[float]]:
    """Compute Euclidean distance matrix between all pairs of cities."""
    n = len(cities)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        x1, y1 = cities[i]
        for j in range(n):
            if i != j:
                x2, y2 = cities[j]
                dist[i][j] = math.hypot(x1 - x2, y1 - y2)
    return dist


def initialize_pheromone(n: int, initial_value: float = 1.0) -> list[list[float]]:
    """Initialize n x n pheromone matrix."""
    return [[initial_value] * n for _ in range(n)]


def calculate_probability(
    current: int,
    visited: list[bool],
    pheromone: list[list[float]],
    distance: list[list[float]],
    alpha: float,
    beta: float,
) -> list[float]:
    """Calculate transition probabilities to unvisited cities."""
    n = len(visited)
    probs = [0.0] * n
    total = 0.0

    for city in range(n):
        if not visited[city]:
            tau = pheromone[current][city] ** alpha
            eta = ((1.0 / distance[current][city]) ** beta) if distance[current][city] > 0 else 1.0
            val = tau * eta
            probs[city] = val
            total += val

    if total == 0.0:
        unvisited = [c for c in range(n) if not visited[c]]
        for c in unvisited:
            probs[c] = 1.0 / len(unvisited)
    else:
        for city in range(n):
            if not visited[city]:
                probs[city] /= total

    return probs


def select_city(probabilities: list[float], rng: random.Random) -> int:
    """Roulette-wheel selection based on transition probabilities."""
    r = rng.random()
    cumulative = 0.0
    for city, p in enumerate(probabilities):
        cumulative += p
        if r <= cumulative:
            return city
    # Fallback to last non-zero probability city
    for city in range(len(probabilities) - 1, -1, -1):
        if probabilities[city] > 0:
            return city
    return 0


def calculate_route_distance(route: list[int], distance: list[list[float]]) -> float:
    """Calculate total tour length returning to the starting city."""
    total = 0.0
    for i in range(len(route) - 1):
        total += distance[route[i]][route[i + 1]]
    total += distance[route[-1]][route[0]]
    return total


def ant_colony_tsp(
    cities: list[tuple[float, float]],
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.5,
    num_ants: int = 10,
    iterations: int = 100,
    q: float = 10.0,
    seed: int = 42,
):
    rng = random.Random(seed)
    n = len(cities)
    distance = calculate_distance_matrix(cities)
    pheromone = initialize_pheromone(n, initial_value=1.0)

    best_route = None
    best_distance = math.inf

    for _ in range(iterations):
        routes = [None] * num_ants
        distances = [0.0] * num_ants

        for ant in range(num_ants):
            route = [0] * n
            visited = [False] * n

            start = rng.randrange(n)
            route[0] = start
            visited[start] = True

            for j in range(1, n):
                current = route[j - 1]
                probs = calculate_probability(current, visited, pheromone, distance, alpha, beta)
                next_city = select_city(probs, rng)
                route[j] = next_city
                visited[next_city] = True

            total_dist = calculate_route_distance(route, distance)
            routes[ant] = route
            distances[ant] = total_dist

            if total_dist < best_distance:
                best_distance = total_dist
                best_route = list(route)

        # Pheromone evaporation
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1.0 - rho)

        # Pheromone deposit for each ant's route
        for ant in range(num_ants):
            ant_route = routes[ant]
            deposit = q / distances[ant] if distances[ant] > 0 else 0.0
            for j in range(n):
                u = ant_route[j]
                v = ant_route[(j + 1) % n]
                pheromone[u][v] += deposit
                pheromone[v][u] += deposit

    return best_route, best_distance


if __name__ == "__main__":
    cities = [(0, 0), (2, 4), (5, 2), (6, 6), (8, 3), (1, 7)]
    alpha = 1
    beta = 2
    rho = 0.5
    num_ants = 10
    iterations = 100

    best_route, best_distance = ant_colony_tsp(
        cities=cities,
        alpha=alpha,
        beta=beta,
        rho=rho,
        num_ants=num_ants,
        iterations=iterations,
    )

    print("Input:")
    print(f"cities array = {cities}")
    print(f"alpha = {alpha}")
    print(f"beta = {beta}")
    print(f"rho = {rho}")
    print(f"Number of ants = {num_ants}")
    print(f"Iterations = {iterations}\n")
    print("Output:")
    print(f"Best Route : {best_route}")
    print(f"Best Distance: {best_distance:.2f}")