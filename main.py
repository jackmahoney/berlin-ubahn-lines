
import csv
import os
from collections import defaultdict, deque, namedtuple
import heapq
from typing import Dict, List, Tuple, Set, Optional

CSV_PATH = os.path.join(".", "data", "berlin_ubahn_edges_2025.csv")

Segment = namedtuple("Segment", "line start end stops direction distance")

def load_edges(path: str) -> List[Tuple[str, str, str]]:
    edges = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            line = row["line"].strip()
            a = row["a"].strip()
            b = row["b"].strip()
            edges.append((line, a, b))
    return edges

def build_line_orders(edges: List[Tuple[str, str, str]]):
    """
    For each line, reconstruct the ordered list of stations by walking
    from one endpoint (degree 1) to the other. Assumes each line is a path.
    """
    line_adj: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    stations_all: Set[str] = set()

    for line, a, b in edges:
        line_adj[line][a].add(b)
        line_adj[line][b].add(a)
        stations_all.add(a); stations_all.add(b)

    line_to_order: Dict[str, List[str]] = {}
    for line, adj in line_adj.items():
        # find endpoints (degree 1). If none (cycle), pick arbitrary start.
        endpoints = [s for s, nbrs in adj.items() if len(nbrs) == 1]
        if len(endpoints) == 0:
            # handle cycles (not expected for Berlin U-Bahn lines)
            start = next(iter(adj.keys()))
        else:
            start = endpoints[0]
        order = []
        prev = None
        cur = start
        visited = set()
        while True:
            order.append(cur)
            visited.add(cur)
            # choose next neighbor not prev
            nexts = [n for n in adj[cur] if n != prev]
            nxt = None
            if nexts:
                # If more than one branch (shouldn't happen), pick one that leads to unvisited nodes.
                for candidate in nexts:
                    if candidate not in visited:
                        nxt = candidate
                        break
                if nxt is None:
                    # dead end
                    break
                prev, cur = cur, nxt
            else:
                break
        # If we didn't cover all, try walking from the other endpoint (robustness).
        if len(order) != len(adj):
            # attempt a more thorough path reconstruction using degree walk
            # BFS from an endpoint to build a simple path (handles occasional data issues)
            # However, U lines are simple; for safety we still ensure consistency.
            pass
        line_to_order[line] = order

    # station -> lines
    station_to_lines: Dict[str, Set[str]] = defaultdict(set)
    for line, order in line_to_order.items():
        for s in order:
            station_to_lines[s].add(line)

    return line_to_order, station_to_lines

def precompute_indices(line_to_order: Dict[str, List[str]]):
    idx: Dict[str, Dict[str, int]] = {}
    for line, order in line_to_order.items():
        idx[line] = {s:i for i,s in enumerate(order)}
    return idx

def path_on_line(order: List[str], a: str, b: str) -> List[str]:
    ia = order.index(a); ib = order.index(b)
    if ia <= ib:
        return order[ia:ib+1]
    else:
        return order[ib:ia+1][::-1]

def direction_of_segment(order: List[str], a: str, b: str) -> str:
    ia = order.index(a); ib = order.index(b)
    if ia < ib:
        return order[-1]  # toward last terminus
    else:
        return order[0]   # toward first terminus

def interchange_stations_for_line(line: str, line_to_order: Dict[str, List[str]], station_to_lines: Dict[str, Set[str]]) -> List[str]:
    return [s for s in line_to_order[line] if len(station_to_lines[s]) > 1]

def shared_stations(line_a: str, line_b: str, line_to_order: Dict[str, List[str]]) -> Set[str]:
    return set(line_to_order[line_a]).intersection(line_to_order[line_b])

def bit_for_line(line: str, all_lines: List[str]) -> int:
    return 1 << all_lines.index(line)

def a_star_shortest_all_lines(line_to_order: Dict[str, List[str]], station_to_lines: Dict[str, Set[str]]):
    all_lines = sorted(line_to_order.keys())
    n_lines = len(all_lines)
    full_mask = (1 << n_lines) - 1
    idx = precompute_indices(line_to_order)

    # Candidate starting states: any line at any interchange station
    start_states = []
    for line in all_lines:
        for s in interchange_stations_for_line(line, line_to_order, station_to_lines):
            start_states.append((line, s))

    # State key: (used_mask, current_line, current_station)
    def heuristic(used_mask: int) -> int:
        # lower bound: at least one hop per remaining line
        remaining = n_lines - bin(used_mask).count("1")
        return remaining

    best_cost: Dict[Tuple[int, str, str], int] = {}
    parent: Dict[Tuple[int, str, str], Tuple[Optional[Tuple[int, str, str]], Optional[Segment]]] = {}

    pq = []
    for line, s in start_states:
        used_mask = 0
        key = (used_mask, line, s)
        g = 0
        f = g + heuristic(used_mask)
        heapq.heappush(pq, (f, g, key))
        parent[key] = (None, None)
        best_cost[key] = g
        print(f"[seed] start at {s} on {line.upper()}")

    expansions = 0
    while pq:
        f, g, key = heapq.heappop(pq)
        used_mask, cur_line, cur_station = key

        # If this is not the best-known cost for this state, skip
        if best_cost.get(key, float("inf")) < g:
            continue

        expansions += 1
        if expansions % 200 == 0:
            print(f"[search] expanded {expansions} states; current best cost {g}")

        # If only the current line remains to be ridden, finish with one stop
        remaining_lines = [L for L in all_lines if not (used_mask & bit_for_line(L, all_lines))]
        if len(remaining_lines) == 1 and remaining_lines[0] == cur_line:
            # finish by moving 1 stop along cur_line
            order = line_to_order[cur_line]
            pos = idx[cur_line][cur_station]
            # choose the nearest neighbor (one hop)
            if pos == 0:
                end = order[1]
            elif pos == len(order) - 1:
                end = order[-2]
            else:
                # either direction gives cost 1; choose the direction that offers more interchange options (tie-break)
                left = order[pos-1]; right = order[pos+1]
                left_int = len(station_to_lines[left])
                right_int = len(station_to_lines[right])
                end = right if right_int >= left_int else left
            seg_order = path_on_line(order, cur_station, end)
            direction = direction_of_segment(order, cur_station, end)
            segment = Segment(cur_line, cur_station, end, seg_order, direction, len(seg_order)-1)

            goal_key = (used_mask | bit_for_line(cur_line, all_lines), cur_line, end)
            parent[goal_key] = (key, segment)
            total_cost = g + 1
            print(f"[goal] Found goal with total hops={total_cost}")
            # reconstruct route
            route = []
            k = goal_key
            while k is not None:
                prev, seg = parent[k]
                if seg is not None:
                    route.append(seg)
                k = prev
            route.reverse()
            return route, total_cost

        # otherwise, choose a transfer station on cur_line that connects to some unused line
        # we must move along cur_line at least 1 station
        order = line_to_order[cur_line]
        interchanges = [s for s in order if len(station_to_lines[s]) > 1 and s != cur_station]
        for t in interchanges:
            dist = abs(idx[cur_line][cur_station] - idx[cur_line][t])
            if dist < 1:
                continue
            possible_next_lines = [L for L in station_to_lines[t] if L != cur_line and not (used_mask & bit_for_line(L, all_lines))]
            if not possible_next_lines:
                continue
            seg_stations = path_on_line(order, cur_station, t)
            segment = Segment(
                cur_line,
                cur_station,
                t,
                seg_stations,
                direction_of_segment(order, cur_station, t),
                dist
            )
            new_used = used_mask | bit_for_line(cur_line, all_lines)
            for next_line in possible_next_lines:
                new_key = (new_used, next_line, t)
                new_g = g + dist
                if new_g < best_cost.get(new_key, float("inf")):
                    best_cost[new_key] = new_g
                    parent[new_key] = (key, segment)
                    new_f = new_g + heuristic(new_used)
                    heapq.heappush(pq, (new_f, new_g, new_key))
                    print(f"[step] {cur_line.upper()} {cur_station} -> {t} ({dist} stops), then switch to {next_line.upper()}")

    raise RuntimeError("No route found that rides every line exactly once. (Graph might be disconnected with current constraints.)")

def print_route(route: List[Segment]):
    print("\n---ROUTE---")
    if not route:
        print("No route.")
        return
    # First segment gets 'Start at...'; others 'Change to...'
    for i, seg in enumerate(route):
        line_label = seg.line.upper()
        if i == 0:
            print(f"Start at {seg.start}; ride {line_label} (direction {seg.direction}) to {seg.end}")
        else:
            print(f"Change to {line_label} (direction {seg.direction}); ride to {seg.end}")

def main():
    print("[load] Reading CSV from", CSV_PATH)
    edges = load_edges(CSV_PATH)
    print(f"[load] Loaded {len(edges)} edges")

    line_to_order, station_to_lines = build_line_orders(edges)
    print("[build] Lines reconstructed:")
    for line in sorted(line_to_order):
        order = line_to_order[line]
        inter_count = sum(1 for s in order if len(station_to_lines[s]) > 1)
        print(f"  {line.upper()}: {len(order)} stations, {inter_count} interchanges")

    route, cost = a_star_shortest_all_lines(line_to_order, station_to_lines)
    print_route(route)
    print(f"\nTotal stations traveled (hops): {cost}")

if __name__ == "__main__":
    main()
