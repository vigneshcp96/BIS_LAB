import random
from dataclasses import dataclass


@dataclass(frozen=True)
class VirtualMachine:
    id: int
    cpu: int
    ram: int
    bandwidth: int


@dataclass(frozen=True)
class PhysicalServer:
    id: int
    cpu_capacity: int
    ram_capacity: int
    bandwidth_capacity: int


def initialize_vms(num_vms: int = 25, seed: int = 42) -> list[VirtualMachine]:
    """Initialize 25 virtual machines with CPU, RAM, and bandwidth demands."""
    rng = random.Random(seed)
    return [
        VirtualMachine(
            id=i,
            cpu=rng.randint(2, 8),
            ram=rng.randint(4, 24),
            bandwidth=rng.randint(50, 250),
        )
        for i in range(num_vms)
    ]


def initialize_servers() -> list[PhysicalServer]:
    """Initialize 6 physical servers with heterogeneous resource capacities."""
    specs = [
        (24, 64, 700),
        (32, 96, 1000),
        (20, 48, 600),
        (40, 128, 1200),
        (28, 80, 850),
        (36, 112, 1100),
    ]
    return [
        PhysicalServer(id=i, cpu_capacity=cpu, ram_capacity=ram, bandwidth_capacity=bw)
        for i, (cpu, ram, bw) in enumerate(specs)
    ]


def evaluate_assignment(
    assignment: list[int],
    vms: list[VirtualMachine],
    servers: list[PhysicalServer],
) -> tuple[bool, float, float]:
    """
    Evaluate a VM-to-server assignment against server capacity constraints.

    Returns:
        (assignment_valid, total_utilization, ga_fitness)
    """
    assignment_valid = True
    total_utilization = 0.0
    overload_penalty = 0.0

    for server in servers:
        cpu_used = 0
        ram_used = 0
        bandwidth_used = 0

        for vm_idx, assigned_server in enumerate(assignment):
            if assigned_server == server.id:
                vm = vms[vm_idx]
                cpu_used += vm.cpu
                ram_used += vm.ram
                bandwidth_used += vm.bandwidth

        if (
            cpu_used > server.cpu_capacity
            or ram_used > server.ram_capacity
            or bandwidth_used > server.bandwidth_capacity
        ):
            assignment_valid = False
            cpu_over = max(0, cpu_used - server.cpu_capacity) / server.cpu_capacity
            ram_over = max(0, ram_used - server.ram_capacity) / server.ram_capacity
            bw_over = (
                max(0, bandwidth_used - server.bandwidth_capacity)
                / server.bandwidth_capacity
            )
            overload_penalty += cpu_over + ram_over + bw_over
        else:
            server_utilization = (
                (cpu_used / server.cpu_capacity)
                + (ram_used / server.ram_capacity)
                + (bandwidth_used / server.bandwidth_capacity)
            ) / 3.0
            total_utilization += server_utilization

    # Feasible assignments are scored by total_utilization; invalid ones get negative fitness.
    ga_fitness = total_utilization if assignment_valid else -overload_penalty
    return assignment_valid, total_utilization, ga_fitness


def select_best_of_random_3(
    population: list[list[int]],
    scores: list[float],
    rng: random.Random,
) -> list[int]:
    """Tournament selection of size 3."""
    indices = rng.sample(range(len(population)), 3)
    best_idx = max(indices, key=lambda idx: scores[idx])
    return population[best_idx]


def crossover(
    parent1: list[int],
    parent2: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Single-point crossover for VM assignment chromosomes."""
    point = rng.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutate(
    assignment: list[int],
    num_servers: int,
    mutation_rate: float,
    rng: random.Random,
) -> list[int]:
    """Randomly reassign VMs to different servers with probability mutation_rate."""
    return [
        rng.randrange(num_servers) if rng.random() < mutation_rate else server_id
        for server_id in assignment
    ]


def vm_placement(
    pop_size: int = 60,
    generations: int = 150,
    mutation_rate: float = 0.05,
    seed: int = 42,
) -> tuple[list[int] | None, float, list[VirtualMachine], list[PhysicalServer]]:
    """Solve Cloud Server VM Placement using a Genetic Algorithm."""
    rng = random.Random(seed)

    # Initialize 25 virtual machines and 6 physical servers
    vms = initialize_vms(num_vms=25, seed=seed)
    servers = initialize_servers()

    # Generate initial VM assignments (population of candidate assignments)
    population = [
        [rng.randrange(len(servers)) for _ in range(len(vms))]
        for _ in range(pop_size)
    ]

    best_utilization = 0.0
    best_assignment: list[int] | None = None

    # WHILE stopping condition is not met
    for _ in range(generations):
        scores: list[float] = []

        for current_assignment in population:
            assignment_valid, total_utilization, ga_fitness = evaluate_assignment(
                current_assignment, vms, servers
            )
            scores.append(ga_fitness)

            if assignment_valid and total_utilization > best_utilization:
                best_utilization = total_utilization
                best_assignment = current_assignment.copy()

        # Generate new VM assignments using Genetic Algorithm (elitism + selection + crossover + mutation)
        best_idx = max(range(len(population)), key=lambda idx: scores[idx])
        new_population = [population[best_idx].copy()]

        while len(new_population) < pop_size:
            parent1 = select_best_of_random_3(population, scores, rng)
            parent2 = select_best_of_random_3(population, scores, rng)
            child1, child2 = crossover(parent1, parent2, rng)
            child1 = mutate(child1, len(servers), mutation_rate, rng)
            child2 = mutate(child2, len(servers), mutation_rate, rng)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    return best_assignment, best_utilization, vms, servers


def print_placement_summary(
    best_assignment: list[int] | None,
    best_utilization: float,
    vms: list[VirtualMachine],
    servers: list[PhysicalServer],
) -> None:
    """Display the best VM placement and per-server resource utilization."""
    if best_assignment is None:
        print("No valid VM assignment found within server capacities.")
        return

    print(f"Best Total Utilization (sum across {len(servers)} servers): {best_utilization:.4f}")
    print(f"Average Server Utilization: {(best_utilization / len(servers)) * 100:.2f}%\n")
    print("VM Assignment List (VM_ID -> Server_ID):")
    print(best_assignment)
    print("\nPer-Server Breakdown:")

    for server in servers:
        assigned_vms = [
            vms[i] for i, srv_id in enumerate(best_assignment) if srv_id == server.id
        ]
        cpu_used = sum(vm.cpu for vm in assigned_vms)
        ram_used = sum(vm.ram for vm in assigned_vms)
        bw_used = sum(vm.bandwidth for vm in assigned_vms)
        util = (
            (cpu_used / server.cpu_capacity)
            + (ram_used / server.ram_capacity)
            + (bw_used / server.bandwidth_capacity)
        ) / 3.0
        vm_ids = [vm.id for vm in assigned_vms]
        print(
            f"Server {server.id}: VMs={vm_ids} | "
            f"CPU {cpu_used}/{server.cpu_capacity}, "
            f"RAM {ram_used}/{server.ram_capacity}, "
            f"BW {bw_used}/{server.bandwidth_capacity} | "
            f"Utilization={util * 100:.2f}%"
        )


if __name__ == "__main__":
    best_assignment, best_utilization, vms, servers = vm_placement()
    print_placement_summary(best_assignment, best_utilization, vms, servers)
