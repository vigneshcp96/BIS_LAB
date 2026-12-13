import math
import random
from dataclasses import dataclass


HOURS = 24
MIN_SOC = 20.0
MAX_SOC = 90.0
INITIAL_SOC = 50.0


@dataclass(frozen=True)
class BatterySpec:
    capacity_kwh: float = 200.0
    max_charge_kw: float = 35.0
    max_discharge_kw: float = 35.0
    efficiency: float = 0.95
    min_soc: float = MIN_SOC
    max_soc: float = MAX_SOC
    initial_soc: float = INITIAL_SOC


@dataclass(frozen=True)
class DieselSpec:
    min_kw: float = 0.0
    max_kw: float = 80.0
    ramp_limit_kw: float = 25.0
    initial_kw: float = 20.0
    fuel_quad: float = 0.0012
    fuel_linear: float = 0.20


def initialize_microgrid_data() -> tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    BatterySpec,
    DieselSpec,
]:
    """Initialize 24-hour load, solar, wind, TOU grid prices, battery, and diesel specs."""
    load_profile = [
        42, 40, 38, 38, 42, 50,
        62, 75, 84, 88, 92, 95,
        94, 90, 86, 84, 90, 102,
        110, 108, 98, 82, 65, 50,
    ]
    solar_gen = [
        0, 0, 0, 0, 0, 2,
        10, 22, 36, 48, 56, 62,
        64, 58, 48, 34, 18, 5,
        0, 0, 0, 0, 0, 0,
    ]
    wind_gen = [
        18, 20, 22, 19, 17, 15,
        14, 12, 11, 12, 14, 15,
        16, 15, 14, 16, 18, 20,
        22, 21, 19, 18, 17, 18,
    ]
    # Time-of-Use grid electricity tariff ($/kWh)
    grid_prices = [
        0.14, 0.14, 0.14, 0.14, 0.14, 0.16,
        0.18, 0.22, 0.24, 0.24, 0.24, 0.24,
        0.24, 0.24, 0.24, 0.24, 0.28, 0.36,
        0.38, 0.38, 0.34, 0.26, 0.18, 0.14,
    ]
    return (
        [float(v) for v in load_profile],
        [float(v) for v in solar_gen],
        [float(v) for v in wind_gen],
        grid_prices,
        BatterySpec(),
        DieselSpec(),
    )


def evaluate_schedule(
    schedule: list[float],
    load_profile: list[float],
    solar_gen: list[float],
    wind_gen: list[float],
    grid_prices: list[float],
    battery: BatterySpec,
    diesel: DieselSpec,
    max_grid_import: float = 90.0,
) -> tuple[bool, float, float, list[dict[str, float]]]:
    """
    Evaluate a 24-hour microgrid schedule (48 decision variables: [diesel_h, batt_h] * 24).

    Returns:
        (valid, total_cost, gwo_fitness, hourly_details)
    """
    total_cost = 0.0
    valid = True
    penalty = 0.0

    soc = battery.initial_soc
    prev_diesel = diesel.initial_kw
    hourly_details: list[dict[str, float]] = []

    for h in range(HOURS):
        diesel_out = schedule[2 * h]
        batt_power = schedule[2 * h + 1]  # >0: discharging, <0: charging

        renewable_avail = solar_gen[h] + wind_gen[h]
        net_after_dispatch = load_profile[h] - renewable_avail - diesel_out - batt_power

        if net_after_dispatch >= 0.0:
            renewable_used = renewable_avail
            grid_import = net_after_dispatch
        else:
            # Curtail excess renewable generation if supply exceeds load
            curtail = -net_after_dispatch
            if curtail <= renewable_avail:
                renewable_used = renewable_avail - curtail
                grid_import = 0.0
            else:
                renewable_used = 0.0
                grid_import = 0.0
                valid = False
                penalty += (curtail - renewable_avail) * 20.0

        if grid_import > max_grid_import:
            valid = False
            penalty += (grid_import - max_grid_import) * 20.0

        # Power balance check: renewable_used + diesel_out + batt_power + grid_import == load
        power_balance = renewable_used + diesel_out + batt_power + grid_import

        # Update battery State of Charge (SOC %)
        if batt_power >= 0.0:
            energy_delta = (batt_power / battery.efficiency) / battery.capacity_kwh * 100.0
            soc -= energy_delta
        else:
            energy_delta = (-batt_power * battery.efficiency) / battery.capacity_kwh * 100.0
            soc += energy_delta

        if soc < battery.min_soc:
            valid = False
            penalty += (battery.min_soc - soc) * 30.0
        elif soc > battery.max_soc:
            valid = False
            penalty += (soc - battery.max_soc) * 30.0

        # Check diesel generator ramp-rate constraint
        ramp = abs(diesel_out - prev_diesel)
        if ramp > diesel.ramp_limit_kw:
            valid = False
            penalty += (ramp - diesel.ramp_limit_kw) * 25.0
        prev_diesel = diesel_out

        # Calculate diesel fuel cost and grid-import cost
        diesel_cost = diesel.fuel_quad * (diesel_out**2) + diesel.fuel_linear * diesel_out
        grid_cost = grid_import * grid_prices[h]
        total_cost += diesel_cost + grid_cost

        hourly_details.append(
            {
                "hour": float(h + 1),
                "load": load_profile[h],
                "renewable_used": renewable_used,
                "diesel": diesel_out,
                "battery": batt_power,
                "grid_import": grid_import,
                "balance": power_balance,
                "soc": soc,
                "cost": diesel_cost + grid_cost,
            }
        )

    gwo_fitness = total_cost + (penalty * 100.0 if not valid else 0.0)
    return valid, total_cost, gwo_fitness, hourly_details


def clamp_vector(vec: list[float], lb: list[float], ub: list[float]) -> list[float]:
    """Clamp each dimension j into [lb[j], ub[j]]."""
    return [max(lb[j], min(ub[j], vec[j])) for j in range(len(vec))]


def microgrid_optimization(
    num_wolves: int = 40,
    max_iter: int = 400,
    seed: int = 42,
) -> tuple[list[float] | None, float, list[dict[str, float]]]:
    """Optimize 24-hour microgrid economic dispatch using Grey Wolf Optimizer (GWO)."""
    rng = random.Random(seed)
    load_profile, solar_gen, wind_gen, grid_prices, battery, diesel = (
        initialize_microgrid_data()
    )

    d = HOURS * 2
    lb: list[float] = []
    ub: list[float] = []
    for _ in range(HOURS):
        lb.extend([diesel.min_kw, -battery.max_charge_kw])
        ub.extend([diesel.max_kw, battery.max_discharge_kw])

    # Initialize Alpha, Beta, and Delta wolves
    x_alpha = [0.0] * d
    alpha_score = math.inf
    x_beta = [0.0] * d
    beta_score = math.inf
    x_delta = [0.0] * d
    delta_score = math.inf

    # Generate initial 24-hour power schedules
    population = [
        [lb[j] + rng.random() * (ub[j] - lb[j]) for j in range(d)]
        for _ in range(num_wolves)
    ]

    best_cost = math.inf
    best_schedule: list[float] | None = None
    best_details: list[dict[str, float]] = []

    for t in range(max_iter):
        for i in range(num_wolves):
            population[i] = clamp_vector(population[i], lb, ub)
            valid, total_cost, fitness, details = evaluate_schedule(
                population[i],
                load_profile,
                solar_gen,
                wind_gen,
                grid_prices,
                battery,
                diesel,
            )

            if valid and total_cost < best_cost:
                best_cost = total_cost
                best_schedule = list(population[i])
                best_details = details

            # Update Alpha, Beta, and Delta wolves using penalized GWO fitness
            if fitness < alpha_score:
                delta_score = beta_score
                x_delta = list(x_beta)
                beta_score = alpha_score
                x_beta = list(x_alpha)
                alpha_score = fitness
                x_alpha = list(population[i])
            elif fitness < beta_score:
                delta_score = beta_score
                x_delta = list(x_beta)
                beta_score = fitness
                x_beta = list(population[i])
            elif fitness < delta_score:
                delta_score = fitness
                x_delta = list(population[i])

        # Generate new power schedules using Grey Wolf Optimizer position updates
        a = 2.0 - t * (2.0 / max_iter)
        for i in range(num_wolves):
            for j in range(d):
                r1, r2 = rng.random(), rng.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                X1 = x_alpha[j] - A1 * abs(C1 * x_alpha[j] - population[i][j])

                r1, r2 = rng.random(), rng.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                X2 = x_beta[j] - A2 * abs(C2 * x_beta[j] - population[i][j])

                r1, r2 = rng.random(), rng.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                X3 = x_delta[j] - A3 * abs(C3 * x_delta[j] - population[i][j])

                population[i][j] = (X1 + X2 + X3) / 3.0

    return best_schedule, best_cost, best_details


def print_dispatch_summary(
    best_schedule: list[float] | None,
    best_cost: float,
    details: list[dict[str, float]],
) -> None:
    """Display the optimal 24-hour microgrid dispatch schedule and total cost."""
    if best_schedule is None:
        print("No feasible 24-hour microgrid schedule found within SOC and ramp constraints.")
        return

    print(f"Best Total 24-Hour Dispatch Cost: ${best_cost:.2f}\n")
    print(
        "Hour |  Load  | RenUsed | Diesel | Battery | GridImp |  SOC(%) |  Cost($)"
    )
    print("-" * 76)
    for row in details:
        print(
            f" {int(row['hour']):2d}  | "
            f"{row['load']:6.1f} | "
            f"{row['renewable_used']:7.1f} | "
            f"{row['diesel']:6.1f} | "
            f"{row['battery']:7.1f} | "
            f"{row['grid_import']:7.1f} | "
            f"{row['soc']:7.2f} | "
            f"{row['cost']:8.2f}"
        )


if __name__ == "__main__":
    best_schedule, best_cost, best_details = microgrid_optimization()
    print_dispatch_summary(best_schedule, best_cost, best_details)
