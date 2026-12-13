import math
import random
from dataclasses import dataclass


NUM_SENSORS = 30
NUM_SINKS = 2
MAX_HOPS = 4
FIELD_SIZE = 100.0
COMM_RANGE = 42.0

# First-order radio energy model parameters (Joules)
PACKET_BITS = 4000
E_ELEC = 50e-9
E_FS = 10e-12
E_MP = 0.0013e-12
E_DA = 5e-9
CH_OVERHEAD = 0.4e-3  # Cluster formation, TDMA scheduling, and beacon overhead per CH
D0 = math.sqrt(E_FS / E_MP)


@dataclass(frozen=True)
class Node:
    id: int
    x: float
    y: float
    is_sink: bool = False


@dataclass
class WSNTopology:
    cluster_heads: list[bool]  # length NUM_SENSORS
    ch_next_hop: dict[int, int]  # CH sensor_id -> next node_id (another CH or sink_id >= NUM_SENSORS)


def dist(a: Node, b: Node) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def tx_energy(d: float) -> float:
    if d < D0:
        return PACKET_BITS * (E_ELEC + E_FS * (d**2))
    return PACKET_BITS * (E_ELEC + E_MP * (d**4))


def rx_energy() -> float:
    return PACKET_BITS * E_ELEC


def initialize_network(seed: int = 42) -> tuple[list[Node], list[Node]]:
    """Initialize 30 sensor nodes and 2 sink nodes in a 100m x 100m area."""
    rng = random.Random(seed)
    sensors = [
        Node(id=i, x=round(rng.uniform(5.0, 95.0), 2), y=round(rng.uniform(5.0, 95.0), 2))
        for i in range(NUM_SENSORS)
    ]
    sinks = [
        Node(id=NUM_SENSORS, x=25.0, y=50.0, is_sink=True),
        Node(id=NUM_SENSORS + 1, x=75.0, y=50.0, is_sink=True),
    ]
    return sensors, sinks


def build_ch_routing(
    cluster_heads: list[bool],
    sensors: list[Node],
    sinks: list[Node],
    rng: random.Random,
    explore_prob: float = 0.0,
) -> dict[int, int]:
    """
    Build routing next-hops from each cluster head toward the 2 sinks within COMM_RANGE.
    Uses shortest-distance next-hops with optional stochastic exploration.
    """
    all_nodes = sensors + sinks
    ch_ids = [i for i, is_ch in enumerate(cluster_heads) if is_ch]
    sink_ids = [s.id for s in sinks]
    next_hop: dict[int, int] = {}

    # Compute hop-bounded distance-to-sink for CHs via Bellman-Ford style relaxation
    dist_to_sink: dict[int, float] = {sid: 0.0 for sid in sink_ids}
    for _ in range(MAX_HOPS):
        updated = dict(dist_to_sink)
        for cid in ch_ids:
            best_d = dist_to_sink.get(cid, math.inf)
            for target_id in sink_ids + ch_ids:
                if target_id == cid or target_id not in dist_to_sink:
                    continue
                d = dist(all_nodes[cid], all_nodes[target_id])
                if d <= COMM_RANGE and dist_to_sink[target_id] + d < best_d:
                    best_d = dist_to_sink[target_id] + d
            updated[cid] = best_d
        dist_to_sink = updated

    for cid in ch_ids:
        candidates = [
            tid
            for tid in sink_ids + ch_ids
            if tid != cid
            and dist(all_nodes[cid], all_nodes[tid]) <= COMM_RANGE
            and dist_to_sink.get(tid, math.inf) < dist_to_sink.get(cid, math.inf)
        ]
        if candidates:
            if explore_prob > 0.0 and rng.random() < explore_prob:
                next_hop[cid] = rng.choice(candidates)
            else:
                next_hop[cid] = min(
                    candidates,
                    key=lambda tid: dist(all_nodes[cid], all_nodes[tid])
                    + dist_to_sink.get(tid, math.inf),
                )
    return next_hop


def trace_path_to_sink(
    start_ch: int,
    ch_next_hop: dict[int, int],
    all_nodes: list[Node],
) -> tuple[bool, list[int]]:
    """Trace routing path from a cluster head to a sink; detects cycles and disconnects."""
    path = [start_ch]
    visited = {start_ch}
    cur = start_ch

    while cur < NUM_SENSORS:
        if cur not in ch_next_hop:
            return False, path
        nxt = ch_next_hop[cur]
        if dist(all_nodes[cur], all_nodes[nxt]) > COMM_RANGE:
            return False, path
        if nxt in visited:
            return False, path
        path.append(nxt)
        visited.add(nxt)
        cur = nxt
        if len(path) > MAX_HOPS + 2:
            return False, path

    return True, path


def evaluate_topology(
    topology: WSNTopology,
    sensors: list[Node],
    sinks: list[Node],
) -> tuple[bool, float, float, dict[int, list[int]]]:
    """
    Evaluate WSN topology for reachability, hop limits (<= 4), and total energy (Joules).

    Returns:
        (valid, total_energy, pca_fitness, sensor_paths)
    """
    all_nodes = sensors + sinks
    ch_ids = [i for i, is_ch in enumerate(topology.cluster_heads) if is_ch]

    total_energy = 0.0
    valid = True
    penalty = 0.0
    sensor_paths: dict[int, list[int]] = {}
    ch_paths: dict[int, list[int]] = {}

    if not ch_ids:
        return False, math.inf, 1e6, {}

    # Account for cluster-head formation/scheduling overhead per selected CH
    total_energy += len(ch_ids) * CH_OVERHEAD

    # 1. Assign each sensor node to a reachable cluster head and compute node energy
    for node in sensors:
        if topology.cluster_heads[node.id]:
            assigned_ch = node.id
            ok, ch_path = trace_path_to_sink(assigned_ch, topology.ch_next_hop, all_nodes)
            ch_paths[assigned_ch] = ch_path
            full_path = ch_path
            if ok and len(ch_path) >= 2:
                # CH transmits aggregated cluster packet to its next hop
                node_energy = tx_energy(dist(all_nodes[node.id], all_nodes[ch_path[1]]))
            else:
                node_energy = 0.0
                valid = False
                penalty += 1.0
        else:
            reachable_chs = [
                cid
                for cid in ch_ids
                if dist(node, sensors[cid]) <= COMM_RANGE
            ]
            if not reachable_chs:
                valid = False
                penalty += 2.0
                sensor_paths[node.id] = [node.id]
                continue

            assigned_ch = min(reachable_chs, key=lambda cid: dist(node, sensors[cid]))
            d_to_ch = dist(node, sensors[assigned_ch])

            # Sensor transmits to CH; CH spends reception + data-aggregation energy
            node_energy = tx_energy(d_to_ch) + rx_energy() + (PACKET_BITS * E_DA)

            ok, ch_path = trace_path_to_sink(assigned_ch, topology.ch_next_hop, all_nodes)
            full_path = [node.id] + ch_path
            if not ok:
                valid = False
                penalty += 1.0

        sensor_paths[node.id] = full_path
        total_energy += node_energy

    # Add multi-hop relay energy once per CH aggregated packet along CH -> Sink paths
    for ch_path in ch_paths.values():
        for k in range(1, len(ch_path) - 1):
            u, v = ch_path[k], ch_path[k + 1]
            if u < NUM_SENSORS:
                total_energy += rx_energy() + tx_energy(dist(all_nodes[u], all_nodes[v]))

    # 2. Check hop count on every sensor-to-sink routing path
    for sid, path in sensor_paths.items():
        if not path or path[-1] < NUM_SENSORS:
            valid = False
            penalty += 1.0
        else:
            hops = len(path) - 1
            if hops > MAX_HOPS:
                valid = False
                penalty += float(hops - MAX_HOPS)

    pca_fitness = total_energy + (penalty * 0.5 if not valid else 0.0)
    return valid, total_energy, pca_fitness, sensor_paths


def random_topology(
    sensors: list[Node],
    sinks: list[Node],
    rng: random.Random,
    ch_prob: float = 0.22,
) -> WSNTopology:
    """Generate an initial random set of cluster heads and routing paths."""
    cluster_heads = [rng.random() < ch_prob for _ in range(NUM_SENSORS)]
    if not any(cluster_heads):
        cluster_heads[rng.randrange(NUM_SENSORS)] = True
    ch_next_hop = build_ch_routing(cluster_heads, sensors, sinks, rng, explore_prob=0.15)
    return WSNTopology(cluster_heads=cluster_heads, ch_next_hop=ch_next_hop)


def get_moore_neighbors(
    grid: list[list[WSNTopology]],
    fitness_grid: list[list[float]],
    r: int,
    c: int,
) -> tuple[WSNTopology, float]:
    """Return the fittest Moore neighbor topology and its fitness around (r, c)."""
    rows, cols = len(grid), len(grid[0])
    best_nb = grid[r][c]
    best_fit = fitness_grid[r][c]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and fitness_grid[nr][nc] < best_fit:
                best_fit = fitness_grid[nr][nc]
                best_nb = grid[nr][nc]
    return best_nb, best_fit


def wsn_optimization(
    rows: int = 5,
    cols: int = 5,
    iterations: int = 60,
    seed: int = 42,
) -> tuple[WSNTopology | None, float, list[Node], list[Node]]:
    """Optimize 30-node, 2-sink WSN topology using Parallel Cellular Algorithm."""
    rng = random.Random(seed)
    sensors, sinks = initialize_network(seed=seed)

    # Generate initial cluster heads and routing paths across a 2D cellular grid
    grid = [
        [random_topology(sensors, sinks, rng) for _ in range(cols)]
        for _ in range(rows)
    ]

    best_energy = math.inf
    best_topology: WSNTopology | None = None

    for _ in range(iterations):
        cell_fitness = [[math.inf] * cols for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):
                valid, total_energy, fit, _ = evaluate_topology(
                    grid[r][c], sensors, sinks
                )
                cell_fitness[r][c] = fit
                if valid and total_energy < best_energy:
                    best_energy = total_energy
                    best_topology = WSNTopology(
                        cluster_heads=list(grid[r][c].cluster_heads),
                        ch_next_hop=dict(grid[r][c].ch_next_hop),
                    )

        # Parallel synchronous update using Moore neighborhood
        new_grid: list[list[WSNTopology]] = []
        for r in range(rows):
            new_row: list[WSNTopology] = []
            for c in range(cols):
                cur = grid[r][c]
                cur_fit = cell_fitness[r][c]

                best_nb, best_nb_fit = get_moore_neighbors(grid, cell_fitness, r, c)

                # Crossover / local adaptation toward fitter neighbor + stochastic mutation
                if best_nb_fit < cur_fit:
                    new_ch = [
                        best_nb.cluster_heads[i] if rng.random() < 0.65 else cur.cluster_heads[i]
                        for i in range(NUM_SENSORS)
                    ]
                    mut_rate = 0.05
                else:
                    new_ch = list(cur.cluster_heads)
                    mut_rate = 0.12

                for i in range(NUM_SENSORS):
                    if rng.random() < mut_rate:
                        new_ch[i] = not new_ch[i]

                if not any(new_ch):
                    new_ch[rng.randrange(NUM_SENSORS)] = True

                new_next_hop = build_ch_routing(
                    new_ch, sensors, sinks, rng, explore_prob=0.10
                )
                new_row.append(WSNTopology(cluster_heads=new_ch, ch_next_hop=new_next_hop))
            new_grid.append(new_row)

        grid = new_grid

    return best_topology, best_energy, sensors, sinks


def print_wsn_summary(
    best_topology: WSNTopology | None,
    best_energy: float,
    sensors: list[Node],
    sinks: list[Node],
) -> None:
    """Display optimal cluster heads, energy, hop distribution, and sample routing paths."""
    if best_topology is None:
        print("No valid WSN topology found within 4-hop constraint.")
        return

    valid, total_energy, _, sensor_paths = evaluate_topology(
        best_topology, sensors, sinks
    )
    ch_ids = [i for i, is_ch in enumerate(best_topology.cluster_heads) if is_ch]
    hop_counts = [len(path) - 1 for path in sensor_paths.values()]

    print(f"Sensors: {len(sensors)} | Sinks: {len(sinks)} | Max Hops Allowed: {MAX_HOPS}")
    print(f"Valid Topology: {valid}")
    print(f"Best Total Energy Consumption: {best_energy * 1000:.4f} mJ ({best_energy:.6f} J)")
    print(f"Selected Cluster Heads ({len(ch_ids)}): {ch_ids}")
    print(f"Max Hop Count Observed: {max(hop_counts)} | Avg Hops: {sum(hop_counts) / len(hop_counts):.2f}")
    print("\nCluster Head -> Sink Routing:")
    for cid in ch_ids:
        print(f"  CH {cid:2d} -> Path {sensor_paths[cid]}")


if __name__ == "__main__":
    best_topology, best_energy, sensors, sinks = wsn_optimization()
    print_wsn_summary(best_topology, best_energy, sensors, sinks)
