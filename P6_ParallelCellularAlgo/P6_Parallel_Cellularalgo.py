import random


def objective_function(x: float, y: float) -> float:
    """Function to minimize: f(x, y) = x^2 + y^2 (global minimum at (0, 0) = 0.0)."""
    return x**2 + y**2


def get_neighbors(grid, r: int, c: int):
    """Return valid Moore neighborhood cells around (r, c)."""
    rows, cols = len(grid), len(grid[0])
    neighbors = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                neighbors.append(grid[nr][nc])
    return neighbors


def parallel_cellular_algorithm(
    rows: int = 5,
    cols: int = 5,
    iterations: int = 30,
    bound: float = 10.0,
    step_size: float = 0.35,
    seed: int = 42,
):
    rng = random.Random(seed)

    # Step 3: Initialize population on a 2D grid
    grid = [
        [(rng.uniform(-bound, bound), rng.uniform(-bound, bound)) for _ in range(cols)]
        for _ in range(rows)
    ]

    def eval_cell(cell):
        return objective_function(cell[0], cell[1])

    best_pos = min((cell for row in grid for cell in row), key=eval_cell)
    best_fitness = eval_cell(best_pos)

    # Steps 4-6: Iterate state updates and fitness evaluations
    for iteration in range(1, iterations + 1):
        new_grid = [[(0.0, 0.0) for _ in range(cols)] for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):
                cx, cy = grid[r][c]
                c_fit = objective_function(cx, cy)

                neighbors = get_neighbors(grid, r, c)
                best_nb = min(neighbors, key=eval_cell)
                nb_fit = eval_cell(best_nb)

                if nb_fit < c_fit:
                    # Move toward better neighbor with stochastic perturbation
                    nx = cx + step_size * (best_nb[0] - cx) + rng.uniform(-0.1, 0.1)
                    ny = cy + step_size * (best_nb[1] - cy) + rng.uniform(-0.1, 0.1)
                else:
                    # Mild local exploration
                    nx = cx + rng.uniform(-0.25, 0.25)
                    ny = cy + rng.uniform(-0.25, 0.25)

                nx = max(-bound, min(bound, nx))
                ny = max(-bound, min(bound, ny))
                new_grid[r][c] = (nx, ny)

        grid = new_grid

        for row in grid:
            for cell in row:
                fit = eval_cell(cell)
                if fit < best_fitness:
                    best_fitness = fit
                    best_pos = cell

        if iteration in (1, 10, 20, iterations):
            print(
                f"Iteration {iteration:2d} | Best Fitness: {best_fitness:.6f} "
                f"at ({best_pos[0]:.4f}, {best_pos[1]:.4f})"
            )

    # Step 7: Output the best solution
    return best_pos, best_fitness


if __name__ == "__main__":
    best_position, best_score = parallel_cellular_algorithm()
    print("\n--- Final Result (Parallel Cellular Algorithm) ---")
    print(f"Best Solution (x, y): ({best_position[0]:.6f}, {best_position[1]:.6f})")
    print(f"Minimum Objective Value: {best_score:.6f}")