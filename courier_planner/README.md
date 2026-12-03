# Intelligent Courier Planning Prototype

## Overview
This Python prototype combines four algorithmic ideas to plan one courier trip:

1. **Merge sort** ranks parcels by earliest deadline, then highest priority, then highest value.
2. **0/1 knapsack dynamic programming** selects the parcel combination with maximum total value without exceeding vehicle capacity.
3. **Dijkstra's shortest-path algorithm** calculates shortest road distances between the depot and selected delivery points.
4. **Nearest-neighbor TSP approximation** chooses a practical visit order and returns to the depot.

The nearest-neighbor route is an approximation, not a guaranteed optimal TSP solution.

## Requirements
- Python 3.9 or later
- No third-party packages required

## Run
```bash
python courier_planner.py
python courier_planner.py --capacity 15
python courier_planner.py --test
python courier_planner.py --benchmark
```

## Input model
Each parcel contains:
- `parcel_id`: unique parcel identifier
- `destination`: graph node where it must be delivered
- `weight`: positive integer weight unit
- `value`: benefit score used by knapsack
- `deadline`: smaller values mean earlier deadlines
- `priority`: larger values mean more important

The road network is an undirected weighted adjacency dictionary. Edge weights are non-negative distances. Add every delivery destination to the graph.

## Design workflow
```text
Parcel list
   |
   v
Merge sort by deadline / priority
   |
   v
0/1 Knapsack DP  <--- vehicle capacity
   |
   v
Selected parcels and unique delivery points
   |
   v
Dijkstra from each required point
   |
   v
Pairwise shortest-path distance matrix
   |
   v
Nearest-neighbor TSP approximation
   |
   v
Ordered route + road-level path + distance
```

## Complexity
Let `n` be the number of parcels, `C` the integer capacity, `V` graph vertices, `E` graph edges, and `k` selected delivery points.

| Component | Time complexity | Notes |
|---|---:|---|
| Merge sort | O(n log n) | Stable sorting |
| Knapsack DP | O(nC) | Pseudo-polynomial; capacity should use sensible integer units |
| One Dijkstra run | O((V + E) log V) | With a binary heap |
| Pairwise shortest paths | O(k(V + E) log V) | One Dijkstra run per required location |
| Nearest neighbor | O(k²) | Simple TSP heuristic |

## Important modelling limitation
The knapsack objective maximizes the supplied `value`; the deadline and priority fields determine sorting order but are not hard delivery-time constraints. In a production system, add travel-time estimates, service times, time windows, parcel compatibility, and a deadline-aware routing objective. Also note that selecting a parcel set and then routing it is a simplified two-stage model: a fully integrated vehicle-routing/knapsack problem is more complex.

## Suggested evidence for the capstone
- Screenshot of the default run showing sorted parcels, chosen load, DP table and route.
- Screenshot of `--test` reporting all tests passed.
- CSV-like timing output from `--benchmark` for increasing parcel counts.
- Explain why the greedy nearest-neighbor TSP method is approximate and why DP runtime depends on capacity as well as parcel count.

## Suggested experiments
1. Keep capacity fixed and increase parcel count (benchmark mode).
2. Keep parcel count fixed and increase capacity to observe the DP cost.
3. Increase the number of graph nodes and edges to observe Dijkstra scaling.
4. Compare nearest-neighbor route length against a brute-force optimal route on tiny graphs (for example, 4–7 stops).
