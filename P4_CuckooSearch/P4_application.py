import math
import random
from dataclasses import dataclass


GRID_SIZE = 50
START = (0, 0)
GOAL = (49, 49)
NUM_STATIC_OBSTACLES = 15
NUM_WORKERS = 3
TURN_PENALTY = 2.0


@dataclass(frozen=True)
class MovingWorker:
    id: int
    patrol_path: list[tuple[int, int]]

    def position_at(self, time_step: int) -> tuple[int, int]:
        """Predict worker cell at discrete time step using ping-pong patrol motion."""
        n = len(self.patrol_path)
        if n == 1:
            return self.patrol_path[0]
        cycle = 2 * (n - 1)
        idx = time_step % cycle
        if idx >= n:
            idx = cycle - idx
        return self.patrol_path[idx]


def build_line_cells(p1: tuple[int, int], p2: tuple[int, int]) -> list[tuple[int, int]]:
    """Build an 8-connected discrete path from p1 to p2 (excluding p1, including p2)."""
    x, y = p1
    tx, ty = p2
    cells: list[tuple[int, int]] = []
    while (x, y) != (tx, ty):
        dx = 0 if x == tx else (1 if tx > x else -1)
        dy = 0 if y == ty else (1 if ty > y else -1)
        x += dx
        y += dy
        cells.append((x, y))
    return cells


def initialize_environment(
    seed: int = 42,
) -> tuple[set[tuple[int, int]], list[MovingWorker]]:
    """Initialize 15 static obstacles and predicted paths of 3 moving workers on a 50x50 grid."""
    rng = random.Random(seed)
    static_obstacles: set[tuple[int, int]] = set()

    # Place 15 static obstacles (including a few near the main diagonal to challenge straight paths)
    preset_obstacles = [
        (12, 12),
        (13, 12),
        (12, 13),
        (24, 24),
        (25, 24),
        (24, 25),
        (36, 36),
    ]
    for cell in preset_obstacles:
        static_obstacles.add(cell)

    while len(static_obstacles) < NUM_STATIC_OBSTACLES:
        cell = (rng.randint(3, GRID_SIZE - 4), rng.randint(3, GRID_SIZE - 4))
        if cell not in (START, GOAL):
            static_obstacles.add(cell)

    # 3 moving workers patrolling corridors across the grid
    worker_segments = [
        ((10, 22), (26, 22)),
        ((28, 12), (28, 34)),
        ((18, 38), (40, 38)),
    ]
    workers: list[MovingWorker] = []
    for wid, (a, b) in enumerate(worker_segments):
        patrol = [a] + build_line_cells(a, b)
        workers.append(MovingWorker(id=wid, patrol_path=patrol))

    return static_obstacles, workers


def waypoints_to_path(waypoints: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Convert continuous intermediate waypoints into a discrete grid path from START to GOAL."""
    points = [START] + [
        (
            max(0, min(GRID_SIZE - 1, int(round(wx)))),
            max(0, min(GRID_SIZE - 1, int(round(wy)))),
        )
        for wx, wy in waypoints
    ] + [GOAL]

    path = [START]
    for i in range(len(points) - 1):
        segment = build_line_cells(path[-1], points[i + 1])
        path.extend(segment)
    return path


def evaluate_path(
    candidate_path: list[tuple[int, int]],
    static_obstacles: set[tuple[int, int]],
    workers: list[MovingWorker],
    turn_penalty: float = TURN_PENALTY,
) -> tuple[bool, float, int, float, float]:
    """
    Evaluate a candidate grid path against static obstacles and dynamic worker positions.

    Returns:
        (collision, distance, turns, path_cost, cuckoo_fitness)
    """
    distance = 0.0
    turns = 0
    collision = False
    collision_count = 0

    for t, cell in enumerate(candidate_path):
        # Check static obstacles and predicted moving worker positions at arrival time t
        blocked = cell in static_obstacles or any(
            worker.position_at(t) == cell for worker in workers
        )
        if blocked:
            collision = True
            collision_count += 1

        if t > 0:
            prev = candidate_path[t - 1]
            distance += math.hypot(cell[0] - prev[0], cell[1] - prev[1])

    # Count sharp turns (angle >= 90 degrees between consecutive steps)
    for t in range(1, len(candidate_path) - 1):
        dx1 = candidate_path[t][0] - candidate_path[t - 1][0]
        dy1 = candidate_path[t][1] - candidate_path[t - 1][1]
        dx2 = candidate_path[t + 1][0] - candidate_path[t][0]
        dy2 = candidate_path[t + 1][1] - candidate_path[t][1]
        if (dx1 * dx2 + dy1 * dy2) <= 0:
            turns += 1

    path_cost = distance + turn_penalty * turns
    # Penalize collisions so Cuckoo Search steers nests away from obstacles and workers
    cuckoo_fitness = path_cost + (1000.0 * collision_count if collision else 0.0)
    return collision, distance, turns, path_cost, cuckoo_fitness


def levy_flight(rng: random.Random, beta: float = 1.5) -> float:
    """Generate a step size from a Levy distribution (Mantegna's algorithm)."""
    num_sigma = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
    )
    sigma_u = num_sigma ** (1.0 / beta)
    u = rng.gauss(0.0, sigma_u)
    v = rng.gauss(0.0, 1.0)
    step = u / (abs(v) ** (1.0 / beta))
    return 0.5 * step


def random_waypoints(num_waypoints: int, rng: random.Random) -> list[tuple[float, float]]:
    """Generate random intermediate waypoints distributed roughly from START toward GOAL."""
    waypoints: list[tuple[float, float]] = []
    for k in range(1, num_waypoints + 1):
        base = (k / (num_waypoints + 1)) * (GRID_SIZE - 1)
        wx = max(0.0, min(GRID_SIZE - 1.0, base + rng.uniform(-15.0, 15.0)))
        wy = max(0.0, min(GRID_SIZE - 1.0, base + rng.uniform(-15.0, 15.0)))
        waypoints.append((wx, wy))
    return waypoints


def path_planning(
    num_nests: int = 25,
    num_waypoints: int = 5,
    pa: float = 0.25,
    max_iterations: int = 200,
    seed: int = 42,
) -> tuple[
    list[tuple[int, int]] | None,
    float,
    set[tuple[int, int]],
    list[MovingWorker],
]:
    """Solve 2D Grid Path Planning with Dynamic Obstacles using Cuckoo Search."""
    rng = random.Random(seed)
    static_obstacles, workers = initialize_environment(seed=seed)

    # Generate initial candidate paths (nests of intermediate waypoints)
    nests = [random_waypoints(num_waypoints, rng) for _ in range(num_nests)]
    paths = [waypoints_to_path(w) for w in nests]

    best_cost = math.inf
    best_path: list[tuple[int, int]] | None = None
    nest_fitness = [math.inf] * num_nests

    for _ in range(max_iterations):
        # Evaluate all candidate paths in current population
        for idx, candidate_path in enumerate(paths):
            collision, _dist, _turns, path_cost, fitness = evaluate_path(
                candidate_path, static_obstacles, workers
            )
            nest_fitness[idx] = fitness

            if not collision and path_cost < best_cost:
                best_cost = path_cost
                best_path = list(candidate_path)

        best_nest_idx = min(range(num_nests), key=lambda k: nest_fitness[k])
        best_nest = nests[best_nest_idx]

        # Generate new candidate paths using Cuckoo Search (Levy flight + nest replacement)
        i = rng.randrange(num_nests)
        new_waypoints: list[tuple[float, float]] = []
        for wp_idx in range(num_waypoints):
            step_x = levy_flight(rng)
            step_y = levy_flight(rng)
            wx = nests[i][wp_idx][0] + step_x * (nests[i][wp_idx][0] - best_nest[wp_idx][0] + rng.uniform(-2.0, 2.0))
            wy = nests[i][wp_idx][1] + step_y * (nests[i][wp_idx][1] - best_nest[wp_idx][1] + rng.uniform(-2.0, 2.0))
            wx = max(0.0, min(GRID_SIZE - 1.0, wx))
            wy = max(0.0, min(GRID_SIZE - 1.0, wy))
            new_waypoints.append((wx, wy))

        new_path = waypoints_to_path(new_waypoints)
        collision, _dist, _turns, path_cost, new_fitness = evaluate_path(
            new_path, static_obstacles, workers
        )
        if not collision and path_cost < best_cost:
            best_cost = path_cost
            best_path = list(new_path)

        j = rng.randrange(num_nests)
        if new_fitness < nest_fitness[j]:
            nests[j] = new_waypoints
            paths[j] = new_path
            nest_fitness[j] = new_fitness

        # Abandon worst fraction pa of nests and build new solutions
        num_abandoned = max(1, int(pa * num_nests))
        ranked_indices = sorted(range(num_nests), key=lambda idx: nest_fitness[idx], reverse=True)
        for idx in ranked_indices[:num_abandoned]:
            if idx != best_nest_idx:
                r = rng.random()
                r1 = rng.randrange(num_nests)
                r2 = rng.randrange(num_nests)
                updated_wp: list[tuple[float, float]] = []
                for wp_idx in range(num_waypoints):
                    wx = nests[idx][wp_idx][0] + r * (
                        nests[r1][wp_idx][0] - nests[r2][wp_idx][0]
                    )
                    wy = nests[idx][wp_idx][1] + r * (
                        nests[r1][wp_idx][1] - nests[r2][wp_idx][1]
                    )
                    wx = max(0.0, min(GRID_SIZE - 1.0, wx))
                    wy = max(0.0, min(GRID_SIZE - 1.0, wy))
                    updated_wp.append((wx, wy))
                nests[idx] = updated_wp
                paths[idx] = waypoints_to_path(updated_wp)

    return best_path, best_cost, static_obstacles, workers


def print_path_summary(
    best_path: list[tuple[int, int]] | None,
    best_cost: float,
    static_obstacles: set[tuple[int, int]],
    workers: list[MovingWorker],
) -> None:
    """Print the best collision-free path, cost, distance, turns, and obstacle summary."""
    print(f"Grid: {GRID_SIZE}x{GRID_SIZE} | Start: {START} | Goal: {GOAL}")
    print(f"Static Obstacles ({len(static_obstacles)}): {sorted(static_obstacles)}")
    print(f"Moving Workers: {len(workers)}")

    if best_path is None:
        print("\nNo collision-free path found.")
        return

    collision, distance, turns, path_cost, _ = evaluate_path(
        best_path, static_obstacles, workers
    )
    print(f"\nCollision-Free: {not collision}")
    print(f"Path Steps: {len(best_path) - 1}")
    print(f"Travel Distance: {distance:.2f}")
    print(f"Sharp Turns: {turns}")
    print(f"Best Path Cost (distance + {TURN_PENALTY} * turns): {best_cost:.2f}")
    print(f"Best Path (first 10 & last 5 cells): {best_path[:10]} ... {best_path[-5:]}")


if __name__ == "__main__":
    best_path, best_cost, static_obstacles, workers = path_planning()
    print_path_summary(best_path, best_cost, static_obstacles, workers)
