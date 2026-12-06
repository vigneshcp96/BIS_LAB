import math
import random


def objective_function(x: list[float]) -> float:
    """Sphere function to minimize: f(x) = sum(x_j^2), minimum 0 at origin."""
    return sum(val**2 for val in x)


def clamp_vector(vec: list[float], lb: list[float], ub: list[float]) -> list[float]:
    """Clamp each dimension j of vec into [lb[j], ub[j]]."""
    return [max(lb[j], min(ub[j], vec[j])) for j in range(len(vec))]


def grey_wolf_optimizer(
    f=objective_function,
    d: int = 5,
    lb: list[float] | None = None,
    ub: list[float] | None = None,
    N: int = 30,
    max_iter: int = 200,
    seed: int = 42,
):
    rng = random.Random(seed)

    if lb is None:
        lb = [-10.0] * d
    if ub is None:
        ub = [10.0] * d

    # Initialize alpha, beta, and delta wolves
    x_alpha = [0.0] * d
    alpha_score = math.inf

    x_beta = [0.0] * d
    beta_score = math.inf

    x_delta = [0.0] * d
    delta_score = math.inf

    # Initialize wolf population X of size N x d
    X = [
        [lb[j] + rng.random() * (ub[j] - lb[j]) for j in range(d)]
        for _ in range(N)
    ]

    t = 0
    while t < max_iter:
        for i in range(N):
            X[i] = clamp_vector(X[i], lb, ub)
            fitness = f(X[i])

            # Update Alpha, Beta, and Delta
            if fitness < alpha_score:
                delta_score = beta_score
                x_delta = list(x_beta)
                beta_score = alpha_score
                x_beta = list(x_alpha)
                alpha_score = fitness
                x_alpha = list(X[i])
            elif fitness < beta_score:
                delta_score = beta_score
                x_delta = list(x_beta)
                beta_score = fitness
                x_beta = list(X[i])
            elif fitness < delta_score:
                delta_score = fitness
                x_delta = list(X[i])

        # Linearly decrease 'a' from 2 to 0
        a = 2.0 - t * (2.0 / max_iter)

        # Update positions of all wolves
        for i in range(N):
            for j in range(d):
                # Influence of Alpha
                r1 = rng.random()
                r2 = rng.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * x_alpha[j] - X[i][j])
                X1 = x_alpha[j] - A1 * D_alpha

                # Influence of Beta
                r1 = rng.random()
                r2 = rng.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * x_beta[j] - X[i][j])
                X2 = x_beta[j] - A2 * D_beta

                # Influence of Delta
                r1 = rng.random()
                r2 = rng.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * x_delta[j] - X[i][j])
                X3 = x_delta[j] - A3 * D_delta

                X[i][j] = (X1 + X2 + X3) / 3.0

        t += 1

    return x_alpha, alpha_score


if __name__ == "__main__":
    best_pos, best_fit = grey_wolf_optimizer(
        f=objective_function,
        d=5,
        lb=[-10.0] * 5,
        ub=[10.0] * 5,
        N=30,
        max_iter=200,
    )

    formatted_pos = [0.0 if abs(val) < 1e-15 else round(val, 6) for val in best_pos]
    print("Output")
    print(f"Best fitness (Alpha score) : {best_fit:.10e}")
    print(f"Best position (Alpha pos) : {formatted_pos}")