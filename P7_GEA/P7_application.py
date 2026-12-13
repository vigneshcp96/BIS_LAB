import math
import random


NUM_JOBS = 12
NUM_MACHINES = 4


def initialize_flow_shop_data(
    num_jobs: int = NUM_JOBS,
    num_machines: int = NUM_MACHINES,
    seed: int = 42,
) -> tuple[list[list[int]], list[list[int]], list[list[list[int]]]]:
    """
    Initialize processing times, initial setup times, and sequence-dependent
    setup times for 12 jobs and 4 machines.
    """
    rng = random.Random(seed)

    processing_time = [
        [rng.randint(8, 30) for _ in range(num_machines)]
        for _ in range(num_jobs)
    ]
    initial_setup = [
        [rng.randint(2, 8) for _ in range(num_machines)]
        for _ in range(num_jobs)
    ]
    setup_times = [
        [
            [
                0 if i == j else rng.randint(1, 14)
                for _ in range(num_machines)
            ]
            for j in range(num_jobs)
        ]
        for i in range(num_jobs)
    ]
    return processing_time, initial_setup, setup_times


def express_genes(chromosome: list[float]) -> list[int]:
    """
    Gene Expression step: translate a continuous chromosome of length NUM_JOBS
    into a valid job permutation (random-key encoding).
    """
    return sorted(range(len(chromosome)), key=lambda job: chromosome[job])


def evaluate_sequence(
    sequence: list[int],
    processing_time: list[list[int]],
    initial_setup: list[list[int]],
    setup_times: list[list[list[int]]],
) -> tuple[int, list[list[int]]]:
    """
    Simulate the 4-machine flow shop schedule for a given 12-job permutation
    and return (makespan, completion_matrix).
    """
    completion = [[0] * NUM_MACHINES for _ in range(NUM_JOBS)]

    for machine in range(NUM_MACHINES):
        previous_job: int | None = None
        machine_available = 0

        for position in range(NUM_JOBS):
            job = sequence[position]
            proc = processing_time[job][machine]

            if previous_job is None:
                setup_time = initial_setup[job][machine]
            else:
                setup_time = setup_times[previous_job][job][machine]

            prev_machine_completion = 0 if machine == 0 else completion[job][machine - 1]
            start_time = max(machine_available + setup_time, prev_machine_completion)
            comp_time = start_time + proc

            completion[job][machine] = comp_time
            machine_available = comp_time
            previous_job = job

    makespan = max(completion[job][NUM_MACHINES - 1] for job in sequence)
    return makespan, completion


def tournament_select(
    pop_with_fit: list[tuple[list[float], int]],
    rng: random.Random,
    k: int = 3,
) -> list[float]:
    """Select the lowest-makespan chromosome from k random contenders."""
    contenders = rng.sample(pop_with_fit, k)
    winner = min(contenders, key=lambda item: item[1])
    return list(winner[0])


def crossover(
    p1: list[float],
    p2: list[float],
    rng: random.Random,
    rate: float,
) -> tuple[list[float], list[float]]:
    """Uniform crossover on gene arrays."""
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


def mutate(chromosome: list[float], rng: random.Random, rate: float) -> None:
    """Mutate individual genes within [0.0, 1.0] and occasionally swap two genes."""
    for i in range(len(chromosome)):
        if rng.random() < rate:
            if rng.random() < 0.5:
                chromosome[i] = rng.random()
            else:
                delta = rng.uniform(-0.2, 0.2)
                chromosome[i] = max(0.0, min(1.0, chromosome[i] + delta))

    # Occasional gene-order swap mutation to explore nearby job permutations
    if rng.random() < rate:
        a, b = rng.sample(range(len(chromosome)), 2)
        chromosome[a], chromosome[b] = chromosome[b], chromosome[a]


def flow_shop(
    pop_size: int = 60,
    generations: int = 200,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.12,
    seed: int = 42,
) -> tuple[list[int], int, list[list[int]], list[list[int]], list[list[list[int]]]]:
    """
    Solve the 12-job, 4-machine Flow Shop with Sequence-Dependent Setup Times
    using Optimization via Gene Expression.
    """
    rng = random.Random(seed)
    processing_time, initial_setup, setup_times = initialize_flow_shop_data(seed=seed)

    # Initialize population of chromosomes and express initial job permutations
    population = [[rng.random() for _ in range(NUM_JOBS)] for _ in range(pop_size)]

    best_makespan = math.inf
    best_sequence: list[int] = []
    best_chrom: list[float] = []

    for _ in range(generations):
        evaluated: list[tuple[list[float], int]] = []

        for chrom in population:
            sequence = express_genes(chrom)
            makespan, _ = evaluate_sequence(
                sequence, processing_time, initial_setup, setup_times
            )
            evaluated.append((chrom, makespan))

            if makespan < best_makespan:
                best_makespan = makespan
                best_sequence = list(sequence)
                best_chrom = list(chrom)

        # Generate new job permutations via Gene Expression evolution (elitism + selection + crossover + mutation)
        next_pop = [list(best_chrom)]
        while len(next_pop) < pop_size:
            parent1 = tournament_select(evaluated, rng)
            parent2 = tournament_select(evaluated, rng)

            child1, child2 = crossover(parent1, parent2, rng, crossover_rate)
            mutate(child1, rng, mutation_rate)
            mutate(child2, rng, mutation_rate)

            next_pop.append(child1)
            if len(next_pop) < pop_size:
                next_pop.append(child2)

        population = next_pop

    return best_sequence, int(best_makespan), processing_time, initial_setup, setup_times


def print_schedule_summary(
    best_sequence: list[int],
    best_makespan: int,
    processing_time: list[list[int]],
    initial_setup: list[list[int]],
    setup_times: list[list[list[int]]],
) -> None:
    """Display the best job permutation, makespan, and per-job completion times."""
    makespan, completion = evaluate_sequence(
        best_sequence, processing_time, initial_setup, setup_times
    )
    print(f"Jobs: {NUM_JOBS} | Machines: {NUM_MACHINES}")
    print(f"Best Job Permutation (0-indexed): {best_sequence}")
    print(f"Best Job Permutation (1-indexed): {[j + 1 for j in best_sequence]}")
    print(f"Best Makespan: {best_makespan} (verified={makespan})\n")
    print("Completion Times per Job in Sequence:")
    print("Pos | Job |  M1  |  M2  |  M3  |  M4")
    print("-" * 38)
    for pos, job in enumerate(best_sequence, start=1):
        c = completion[job]
        print(f" {pos:2d} | {job + 1:2d}  | {c[0]:4d} | {c[1]:4d} | {c[2]:4d} | {c[3]:4d}")


if __name__ == "__main__":
    best_sequence, best_makespan, proc, init_setup, setups = flow_shop()
    print_schedule_summary(best_sequence, best_makespan, proc, init_setup, setups)
