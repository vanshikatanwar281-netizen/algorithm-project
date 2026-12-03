"""
Courier Planning Prototype
--------------------------
Algorithms:
1. Merge sort: prioritize parcels by deadline, then priority/value.
2. 0/1 knapsack dynamic programming: choose the most valuable feasible load.
3. Dijkstra: shortest paths between the depot and delivery locations.
4. Nearest-neighbor TSP approximation: order all selected delivery stops.
5. Benchmarking: measure algorithm runtimes on increasing synthetic datasets.

Run:
    python courier_planner.py
    python courier_planner.py --capacity 12
    python courier_planner.py --benchmark

All weights/capacities are integer units (e.g. kg * 1000 for grams).
Graph edges are undirected and have non-negative distances.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass(frozen=True)
class Parcel:
    parcel_id: str
    destination: str
    weight: int
    value: int
    deadline: int       # smaller number = earlier deadline
    priority: int       # larger number = more important


def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """Stable merge sort: earliest deadline, highest priority, then highest value."""
    if len(parcels) <= 1:
        return parcels[:]
    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid])
    right = merge_sort_parcels(parcels[mid:])

    def key(p: Parcel):
        return (p.deadline, -p.priority, -p.value, p.parcel_id)

    result: List[Parcel] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def knapsack_dp(parcels: List[Parcel], capacity: int):
    """
    0/1 knapsack. Each parcel can be selected at most once.
    Returns (selected parcels, total value, total weight, DP table).
    Time: O(n * capacity); space: O(n * capacity).
    """
    if capacity < 0:
        raise ValueError("Capacity cannot be negative.")
    if any(p.weight <= 0 for p in parcels):
        raise ValueError("Every parcel must have a positive weight.")

    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i, parcel in enumerate(parcels, start=1):
        for cap in range(capacity + 1):
            dp[i][cap] = dp[i - 1][cap]
            if parcel.weight <= cap:
                candidate = dp[i - 1][cap - parcel.weight] + parcel.value
                dp[i][cap] = max(dp[i][cap], candidate)

    # Reconstruct the chosen parcels by walking backwards through the table.
    selected = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            parcel = parcels[i - 1]
            selected.append(parcel)
            cap -= parcel.weight
    selected.reverse()

    total_weight = sum(p.weight for p in selected)
    return selected, dp[n][capacity], total_weight, dp


def dijkstra(graph: Dict[str, Dict[str, int]], start: str):
    """Return shortest distances and predecessors from start (non-negative edges)."""
    import heapq

    if start not in graph:
        raise ValueError(f"Unknown graph node: {start}")

    distances = {node: float("inf") for node in graph}
    previous: Dict[str, Optional[str]] = {node: None for node in graph}
    distances[start] = 0
    heap = [(0, start)]

    while heap:
        current_distance, node = heapq.heappop(heap)
        if current_distance != distances[node]:
            continue
        for neighbor, edge_weight in graph[node].items():
            if edge_weight < 0:
                raise ValueError("Dijkstra requires non-negative edge weights.")
            new_distance = current_distance + edge_weight
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = node
                heapq.heappush(heap, (new_distance, neighbor))
    return distances, previous


def reconstruct_path(previous, start: str, end: str) -> List[str]:
    if start == end:
        return [start]
    path = []
    node: Optional[str] = end
    while node is not None:
        path.append(node)
        if node == start:
            return list(reversed(path))
        node = previous[node]
    raise ValueError(f"No path exists from {start} to {end}.")


def shortest_path_matrix(graph, locations: List[str], depot: str):
    """Run Dijkstra from each required location and cache pairwise distances."""
    required = list(dict.fromkeys([depot] + locations))
    distances = {}
    paths = {}
    for source in required:
        dist, prev = dijkstra(graph, source)
        for target in required:
            if dist[target] == float("inf"):
                raise ValueError(f"No route connects {source} to {target}.")
            distances[(source, target)] = dist[target]
            paths[(source, target)] = reconstruct_path(prev, source, target)
    return distances, paths


def nearest_neighbor_tour(stops: List[str], depot: str, distances):
    """
    Approximate TSP: repeatedly visit the nearest unvisited stop, then return
    to the depot. Not guaranteed to find the optimal tour.
    """
    remaining = set(stops)
    remaining.discard(depot)
    current = depot
    order = [depot]
    total = 0

    while remaining:
        next_stop = min(remaining, key=lambda stop: (distances[(current, stop)], stop))
        total += distances[(current, next_stop)]
        order.append(next_stop)
        remaining.remove(next_stop)
        current = next_stop

    if current != depot:
        total += distances[(current, depot)]
        order.append(depot)
    return order, total


def expand_tour(tour: List[str], paths):
    """Expand the stop order into the actual shortest-path road sequence."""
    road = []
    for a, b in zip(tour, tour[1:]):
        segment = paths[(a, b)]
        road.extend(segment if not road else segment[1:])
    return road


def sample_data():
    parcels = [
        Parcel("P01", "A", 4, 30, 2, 3),
        Parcel("P02", "B", 3, 24, 1, 5),
        Parcel("P03", "C", 5, 40, 3, 2),
        Parcel("P04", "D", 2, 18, 1, 4),
        Parcel("P05", "B", 6, 45, 4, 1),
        Parcel("P06", "E", 3, 28, 2, 3),
        Parcel("P07", "C", 2, 16, 5, 2),
    ]
    # Undirected road network; edge weights represent distance units.
    edges = [
        ("DEPOT", "A", 4), ("DEPOT", "B", 7), ("DEPOT", "C", 9),
        ("A", "B", 2), ("A", "D", 5), ("B", "C", 3),
        ("B", "D", 4), ("C", "D", 2), ("C", "E", 6),
        ("D", "E", 3), ("DEPOT", "E", 12),
    ]
    graph = {}
    for a, b, w in edges:
        graph.setdefault(a, {})[b] = w
        graph.setdefault(b, {})[a] = w
    return parcels, graph


def run_demo(capacity=12):
    parcels, graph = sample_data()
    print("\n=== COURIER PLANNING PROTOTYPE ===")
    print(f"Vehicle capacity: {capacity} weight units\n")

    start = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels)
    sort_time = time.perf_counter() - start
    print("1) PARCEL PRIORITY (merge sort)")
    for p in sorted_parcels:
        print(f"   {p.parcel_id}: deadline={p.deadline}, priority={p.priority}, "
              f"weight={p.weight}, value={p.value}, destination={p.destination}")

    start = time.perf_counter()
    selected, value, weight, dp = knapsack_dp(sorted_parcels, capacity)
    dp_time = time.perf_counter() - start
    print("\n2) PACKING PLAN (0/1 knapsack DP)")
    print("   Selected:", ", ".join(p.parcel_id for p in selected) or "None")
    print(f"   Total weight: {weight}/{capacity}")
    print(f"   Total value: {value}")
    print("   DP table: rows = parcels considered; columns = capacity 0..C")
    for row in dp:
        print("   ", row)

    stops = sorted({p.destination for p in selected})
    if not stops:
        print("\nNo parcels fit; no route is required.")
        return

    start = time.perf_counter()
    distances, paths = shortest_path_matrix(graph, stops, "DEPOT")
    dijkstra_time = time.perf_counter() - start

    start = time.perf_counter()
    tour, route_length = nearest_neighbor_tour(stops, "DEPOT", distances)
    road_sequence = expand_tour(tour, paths)
    tsp_time = time.perf_counter() - start

    print("\n3) ROUTE PLAN")
    print("   Selected delivery points:", ", ".join(stops))
    print("   Approximate stop order:", " -> ".join(tour))
    print("   Road-level shortest-path sequence:", " -> ".join(road_sequence))
    print(f"   Total route distance (including return): {route_length}")

    print("\n4) RUNTIME (single demo run; varies by computer)")
    print(f"   Merge sort:       {sort_time:.6f} seconds")
    print(f"   Knapsack DP:      {dp_time:.6f} seconds")
    print(f"   Dijkstra runs:    {dijkstra_time:.6f} seconds")
    print(f"   Nearest neighbor: {tsp_time:.6f} seconds")


def benchmark():
    """Generate reproducible synthetic cases and print timing observations."""
    rng = random.Random(7)
    print("\n=== SCALABILITY BENCHMARK ===")
    print("n_parcels,capacity,merge_sort_s,knapsack_s")
    for n in (20, 50, 100, 200, 400):
        parcels = [
            Parcel(f"P{i}", f"L{rng.randrange(1, 15)}",
                   rng.randrange(1, 10), rng.randrange(5, 100),
                   rng.randrange(1, 10), rng.randrange(1, 6))
            for i in range(n)
        ]
        capacity = 100
        t0 = time.perf_counter()
        ordered = merge_sort_parcels(parcels)
        sort_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        knapsack_dp(ordered, capacity)
        dp_s = time.perf_counter() - t0
        print(f"{n},{capacity},{sort_s:.8f},{dp_s:.8f}")


def run_self_tests():
    """Small correctness checks; raises AssertionError if an algorithm fails."""
    parcels = [
        Parcel("x", "A", 4, 10, 2, 1),
        Parcel("y", "B", 3, 9, 1, 2),
        Parcel("z", "C", 5, 12, 3, 1),
    ]
    ordered = merge_sort_parcels(parcels)
    assert [p.parcel_id for p in ordered] == ["y", "x", "z"]
    selected, value, weight, _ = knapsack_dp(ordered, 7)
    assert weight <= 7 and value == 19

    graph = {"S": {"A": 2, "B": 8}, "A": {"S": 2, "B": 1},
             "B": {"S": 8, "A": 1}}
    dist, prev = dijkstra(graph, "S")
    assert dist["B"] == 3
    assert reconstruct_path(prev, "S", "B") == ["S", "A", "B"]

    matrix = {(a, b): abs(ord(a[0]) - ord(b[0]))
              for a in ["S", "A", "B"] for b in ["S", "A", "B"]}
    tour, length = nearest_neighbor_tour(["A", "B"], "S", matrix)
    assert tour[0] == "S" and tour[-1] == "S" and length >= 0
    print("All self-tests passed.")


def main():
    parser = argparse.ArgumentParser(description="Intelligent courier planning prototype")
    parser.add_argument("--capacity", type=int, default=12,
                        help="maximum vehicle load (default: 12)")
    parser.add_argument("--benchmark", action="store_true",
                        help="run synthetic performance tests")
    parser.add_argument("--test", action="store_true",
                        help="run built-in correctness tests")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
    elif args.benchmark:
        benchmark()
    else:
        run_demo(args.capacity)


if __name__ == "__main__":
    main()
