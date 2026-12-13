import math
import random
from dataclasses import dataclass


NUM_CUSTOMERS = 15
VEHICLE_CAPACITY = 500.0
DEPOT_DEPARTURE_TIME = 480.0  # 08:00 in minutes from midnight
VEHICLE_SPEED = 1.0  # 1 km per minute (60 km/h)


@dataclass(frozen=True)
class Location:
    id: int
    x: float
    y: float
    weight: float = 0.0
    tw_start: float = 0.0
    tw_end: float = 1440.0


def format_time(minutes: float) -> str:
    """Format minutes from midnight as HH:MM."""
    hrs = int(minutes // 60)
    mins = int(round(minutes % 60))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"{hrs:02d}:{mins:02d}"


def initialize_depot_and_customers(
    num_customers: int = NUM_CUSTOMERS,
    seed: int = 42,
) -> tuple[Location, list[Location]]:
    """Initialize central depot and 15 customers with coordinates, weights, and time windows."""
    rng = random.Random(seed)
    depot = Location(id=0, x=50.0, y=50.0)

    # Generate customer positions and delivery weights (total <= 500 kg)
    coords = [(rng.uniform(5.0, 95.0), rng.uniform(5.0, 95.0)) for _ in range(num_customers)]
    weights = [rng.randint(18, 36) for _ in range(num_customers)]

    # Build a nearest-neighbor reference order to derive realistic, feasible time windows
    unvisited = list(range(num_customers))
    cur_x, cur_y = depot.x, depot.y
    ref_arrival_times = [0.0] * num_customers
    t = DEPOT_DEPARTURE_TIME

    while unvisited:
        nxt = min(unvisited, key=lambda idx: math.hypot(coords[idx][0] - cur_x, coords[idx][1] - cur_y))
        dist = math.hypot(coords[nxt][0] - cur_x, coords[nxt][1] - cur_y)
        t += dist / VEHICLE_SPEED
        ref_arrival_times[nxt] = t
        cur_x, cur_y = coords[nxt]
        unvisited.remove(nxt)

    customers = []
    for i in range(num_customers):
        arr = ref_arrival_times[i]
        tw_start = max(DEPOT_DEPARTURE_TIME, round(arr - rng.uniform(35.0, 60.0), 1))
        tw_end = round(arr + rng.uniform(35.0, 60.0), 1)
        customers.append(
            Location(
                id=i + 1,
                x=round(coords[i][0], 2),
                y=round(coords[i][1], 2),
                weight=float(weights[i]),
                tw_start=tw_start,
                tw_end=tw_end,
            )
        )

    return depot, customers


def build_distance_matrix(nodes: list[Location]) -> list[list[float]]:
    """Compute Euclidean distance matrix between depot (index 0) and all customers."""
    n = len(nodes)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                dist[i][j] = math.hypot(nodes[i].x - nodes[j].x, nodes[i].y - nodes[j].y)
    return dist


def evaluate_route(
    route: list[int],
    nodes: list[Location],
    distance_matrix: list[list[float]],
    vehicle_capacity: float = VEHICLE_CAPACITY,
    depot_departure_time: float = DEPOT_DEPARTURE_TIME,
    return_to_depot: bool = True,
) -> tuple[bool, float, float]:
    """
    Evaluate a delivery route against time-window and 500 kg capacity constraints.

    Returns:
        (valid, total_distance, penalty)
    """
    distance = 0.0
    load = 0.0
    current_time = depot_departure_time
    valid = True
    tw_violation = 0.0

    prev = 0  # Central depot
    for cust_idx in route:
        travel_dist = distance_matrix[prev][cust_idx]
        travel_time = travel_dist / VEHICLE_SPEED

        distance += travel_dist
        current_time += travel_time
        customer = nodes[cust_idx]
        load += customer.weight

        if current_time < customer.tw_start:
            valid = False
            tw_violation += customer.tw_start - current_time
        elif current_time > customer.tw_end:
            valid = False
            tw_violation += current_time - customer.tw_end

        if load > vehicle_capacity:
            valid = False

        prev = cust_idx

    if return_to_depot and route:
        distance += distance_matrix[prev][0]

    load_violation = max(0.0, load - vehicle_capacity)
    penalty = tw_violation + (load_violation * 10.0)
    return valid, distance, penalty


def select_next_customer(
    current: int,
    current_time: float,
    unvisited: list[int],
    nodes: list[Location],
    pheromone: list[list[float]],
    distance_matrix: list[list[float]],
    alpha: float,
    beta: float,
    rng: random.Random,
) -> int:
    """Roulette-wheel selection weighted by pheromone, distance, and time-window urgency."""
    weights: list[float] = []
    for nxt in unvisited:
        d = distance_matrix[current][nxt]
        arrival = current_time + (d / VEHICLE_SPEED)
        cust = nodes[nxt]

        # Penalize heuristic attractiveness if arrival falls outside the time window
        if arrival < cust.tw_start:
            tw_factor = 1.0 / (1.0 + (cust.tw_start - arrival))
        elif arrival > cust.tw_end:
            tw_factor = 1.0 / (10.0 + (arrival - cust.tw_end) ** 2)
        else:
            # Prefer customers whose time window closes sooner among feasible options
            slack = max(1.0, cust.tw_end - arrival)
            tw_factor = 1.0 + (10.0 / slack)

        tau = pheromone[current][nxt] ** alpha
        eta = ((1.0 / d) ** beta if d > 0 else 1.0) * tw_factor
        weights.append(tau * eta)

    total = sum(weights)
    if total <= 0.0:
        return rng.choice(unvisited)

    r = rng.random() * total
    cumulative = 0.0
    for cust_idx, w in zip(unvisited, weights):
        cumulative += w
        if r <= cumulative:
            return cust_idx
    return unvisited[-1]


def generate_ant_routes(
    num_ants: int,
    num_customers: int,
    nodes: list[Location],
    pheromone: list[list[float]],
    distance_matrix: list[list[float]],
    alpha: float,
    beta: float,
    rng: random.Random,
) -> list[list[int]]:
    """Construct new routes using Ant Colony Optimization."""
    routes: list[list[int]] = []
    for _ in range(num_ants):
        unvisited = list(range(1, num_customers + 1))
        route: list[int] = []
        current = 0
        current_time = DEPOT_DEPARTURE_TIME

        while unvisited:
            nxt = select_next_customer(
                current,
                current_time,
                unvisited,
                nodes,
                pheromone,
                distance_matrix,
                alpha,
                beta,
                rng,
            )
            current_time += distance_matrix[current][nxt] / VEHICLE_SPEED
            route.append(nxt)
            unvisited.remove(nxt)
            current = nxt

        routes.append(route)
    return routes


def route_optimization(
    num_ants: int = 25,
    iterations: int = 120,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.4,
    q: float = 100.0,
    seed: int = 42,
) -> tuple[list[int] | None, float, Location, list[Location], list[list[float]]]:
    """Solve Time-Window Delivery Route Optimization using Ant Colony Optimization."""
    rng = random.Random(seed)
    depot, customers = initialize_depot_and_customers(NUM_CUSTOMERS, seed=seed)
    nodes = [depot] + customers
    distance_matrix = build_distance_matrix(nodes)

    n = len(nodes)
    pheromone = [[1.0] * n for _ in range(n)]

    # Generate initial routes
    routes = [rng.sample(range(1, n), NUM_CUSTOMERS) for _ in range(num_ants)]
    best_distance = math.inf
    best_route: list[int] | None = None

    for _ in range(iterations):
        evaluated: list[tuple[list[int], bool, float, float]] = []

        for route in routes:
            valid, distance, penalty = evaluate_route(route, nodes, distance_matrix)
            evaluated.append((route, valid, distance, penalty))

            if valid and distance < best_distance:
                best_distance = distance
                best_route = list(route)

        # Pheromone evaporation
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1.0 - rho)

        # Pheromone deposit (feasible routes get full deposit; infeasible routes are penalized)
        for route, valid, distance, penalty in evaluated:
            score = distance if valid else (distance + 20.0 * penalty)
            deposit = q / score if score > 0 else 0.0
            full_path = [0] + route + [0]
            for k in range(len(full_path) - 1):
                u, v = full_path[k], full_path[k + 1]
                pheromone[u][v] += deposit

        # Elitist boost for best valid route found so far
        if best_route is not None:
            elite_deposit = (2.0 * q) / best_distance
            full_best = [0] + best_route + [0]
            for k in range(len(full_best) - 1):
                u, v = full_best[k], full_best[k + 1]
                pheromone[u][v] += elite_deposit

        # Generate new routes using Ant Colony Optimization
        routes = generate_ant_routes(
            num_ants, NUM_CUSTOMERS, nodes, pheromone, distance_matrix, alpha, beta, rng
        )

    return best_route, best_distance, depot, customers, distance_matrix


def print_route_summary(
    best_route: list[int] | None,
    best_distance: float,
    depot: Location,
    customers: list[Location],
    distance_matrix: list[list[float]],
) -> None:
    """Display the best delivery route, schedule, load, and distance."""
    if best_route is None:
        print("No valid route found within time windows and 500 kg capacity.")
        return

    nodes = [depot] + customers
    total_load = sum(nodes[c].weight for c in best_route)
    print(f"Best Valid Route (Depot -> Customers -> Depot): {[0] + best_route + [0]}")
    print(f"Best Total Distance: {best_distance:.2f} km")
    print(f"Total Delivery Load: {total_load:.1f} / {VEHICLE_CAPACITY:.1f} kg\n")
    print("Delivery Schedule:")

    current_time = DEPOT_DEPARTURE_TIME
    prev = 0
    for idx in best_route:
        cust = nodes[idx]
        current_time += distance_matrix[prev][idx] / VEHICLE_SPEED
        print(
            f"  Customer {cust.id:2d} | Arrival={format_time(current_time)} "
            f"| Window=[{format_time(cust.tw_start)}, {format_time(cust.tw_end)}] "
            f"| Weight={cust.weight:.0f} kg"
        )
        prev = idx
    return_time = current_time + (distance_matrix[prev][0] / VEHICLE_SPEED)
    print(f"  Return to Depot (0) at {format_time(return_time)}")


if __name__ == "__main__":
    best_route, best_distance, depot, customers, distance_matrix = route_optimization()
    print_route_summary(best_route, best_distance, depot, customers, distance_matrix)
