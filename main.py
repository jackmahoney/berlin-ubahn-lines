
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


def render_route_diagram_vertical(route: List[Segment], path: str) -> None:
    """
    Vertical (top-to-bottom) schematic of the route.
    - Each hop is a vertical segment; colors follow the U-line.
    - Station dots with alternating left/right labels.
    - Compact legend at the bottom.
    """
    if not route:
        print("[diagram] No route to render.")
        return

    LINE_COLORS = {
        "U1": "#6DB33F",
        "U2": "#E31E2D",
        "U3": "#00A18E",
        "U4": "#FFD300",
        "U5": "#7C4E1F",
        "U6": "#7F2787",
        "U7": "#0F67B5",
        "U8": "#1F3A93",
        "U9": "#F39C12",
    }
    def color_for(line_code: str) -> str:
        return LINE_COLORS.get(line_code.upper(), "#333333")

    # Build complete station chain across segments (merge joint duplicates)
    stations: List[str] = []
    segment_spans = []  # (start_index, end_index_exclusive, line_code)
    cur_index = 0
    for seg in route:
        stops = seg.stops
        if not stations:
            stations.extend(stops)
            segment_spans.append((0, len(stops)-1, seg.line.upper()))
            cur_index = len(stops)-1
        else:
            if stops and stations[-1] == stops[0]:
                stations.extend(stops[1:])
                span_start = cur_index
                cur_index = cur_index + (len(stops)-1)
                segment_spans.append((span_start, cur_index, seg.line.upper()))
            else:
                stations.extend(stops)
                span_start = cur_index
                cur_index = cur_index + len(stops)
                segment_spans.append((span_start, cur_index, seg.line.upper()))

    # Layout (phone friendly)
    hop_gap   = 90   # vertical gap per hop
    margin_x  = 24
    margin_y  = 24
    rail_x    = margin_x + 140  # room for left labels
    r         = 5

    width  = max(360, rail_x + 160)         # ~mobile width
    height = margin_y*2 + hop_gap * max(1, (len(stations)-1)) + 160

    # coordinates per station index (x fixed, y grows)
    coords = {i: (rail_x, margin_y + i * hop_gap) for i in range(len(stations))}

    def esc(t: str) -> str:
        return (t.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"))

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">')
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')
    parts.append(f'<text x="{width/2:.1f}" y="20" text-anchor="middle" '
                 f'font-family="Inter,Arial" font-size="16" font-weight="600">'
                 f'Berlin U-Bahn — ride every line once (schematic)</text>')

    # Backbone
    for i in range(len(stations)-1):
        x1,y1 = coords[i]
        x2,y2 = coords[i+1]
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                     f'stroke="#E0E0E0" stroke-width="10" stroke-linecap="round"/>')

    # Colored segments
    for a, b, line_code in segment_spans:
        for i in range(a, b):
            x1,y1 = coords[i]
            x2,y2 = coords[i+1]
            parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                         f'stroke="{color_for(line_code)}" stroke-width="6" stroke-linecap="round"/>')
        mid_i = (a + b) // 2
        mx,my = coords[mid_i]
        parts.append(f'<text x="{mx+10}" y="{my-8}" font-family="Inter,Arial" font-size="12" '
                     f'fill="{color_for(line_code)}">{esc(line_code)}</text>')

    # Stations + labels (alternate sides)
    change_indices = {span[1] for span in segment_spans}
    for i, name in enumerate(stations):
        x,y = coords[i]
        parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="#111" stroke-width="2"/>')
        is_left = (i % 2 == 0)
        dx = -10 if is_left else 10
        anchor = "end" if is_left else "start"
        label = name
        if i == 0:
            label = f"START: {name}"
        elif i in change_indices:
            label = f"Change @ {name}"
        parts.append(f'<text x="{x+dx}" y="{y+4}" text-anchor="{anchor}" '
                     f'font-family="Inter,Arial" font-size="12">{esc(label)}</text>')

    # Legend at bottom
    legend_y = margin_y + hop_gap * max(1, (len(stations)-1)) + 50
    legend_x = margin_x
    parts.append(f'<text x="{legend_x}" y="{legend_y-14}" font-family="Inter,Arial" '
                 f'font-size="12" font-weight="600">Legend</text>')
    dy = 18
    for i, lc in enumerate(sorted({lc for _,_,lc in segment_spans})):
        y = legend_y + i*dy
        parts.append(f'<rect x="{legend_x}" y="{y-10}" width="18" height="10" fill="{color_for(lc)}"/>')
        parts.append(f'<text x="{legend_x+26}" y="{y-2}" font-family="Inter,Arial" font-size="12">{esc(lc)}</text>')

    parts.append('</svg>')
    svg = "\n".join(parts)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[diagram] Wrote vertical SVG: {path}")

    # Optional PNG if cairosvg present
    try:
        import cairosvg  # optional
        png_path = path.rsplit(".", 1)[0] + ".png"
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=png_path)
        print(f"[diagram] Wrote PNG: {png_path}")
    except Exception as e:
        print(f"[diagram] PNG not produced (cairosvg missing or failed): {e.__class__.__name__}")

def render_route_diagram(route: List[Segment], path: str) -> None:
    """
    Render a simple schematic of the computed route as an SVG (and PNG if cairosvg is available).
    - Single horizontal line, color changes per segment's U-line.
    - Station markers with names.
    - Legend of line colors.
    """
    if not route:
        print("[diagram] No route to render.")
        return

    # Distinct colors (approx metro-like; not claiming official BVG hex codes)
    LINE_COLORS = {
        "U1": "#6DB33F",  # green
        "U2": "#E31E2D",  # red
        "U3": "#00A18E",  # teal
        "U4": "#FFD300",  # yellow
        "U5": "#7C4E1F",  # brown
        "U6": "#7F2787",  # purple
        "U7": "#0F67B5",  # blue
        "U8": "#1F3A93",  # dark blue
        "U9": "#F39C12",  # orange
    }
    def color_for(line_code: str) -> str:
        return LINE_COLORS.get(line_code.upper(), "#333333")

    # Build the full station sequence (dedup consecutive overlap at segment joins)
    stations: List[str] = []
    segment_spans = []  # (start_index, end_index_exclusive, line_code)
    cur_index = 0
    for seg in route:
        stops = seg.stops
        if not stations:
            stations.extend(stops)
            segment_spans.append((0, len(stops)-1, seg.line.upper()))
            cur_index = len(stops)-1
        else:
            # Drop duplicate first stop if it equals previous end
            if stops and stations[-1] == stops[0]:
                stations.extend(stops[1:])
                span_start = cur_index
                cur_index = cur_index + (len(stops)-1)
                segment_spans.append((span_start, cur_index, seg.line.upper()))
            else:
                stations.extend(stops)
                span_start = cur_index
                cur_index = cur_index + len(stops)
                segment_spans.append((span_start, cur_index, seg.line.upper()))

    # Canvas metrics
    station_gap = 100    # px distance per hop
    margin_x = 80
    margin_y = 80
    rail_y   = margin_y + 100
    r = 5  # node radius

    width  = margin_x*2 + station_gap * max(1, (len(stations)-1))
    height = rail_y + 220

    # Precompute station positions
    coords = {}
    for i, name in enumerate(stations):
        x = margin_x + i * station_gap
        y = rail_y
        coords[i] = (x, y)

    # SVG builder
    def esc(t: str) -> str:
        return (t.replace("&","&amp;")
                .replace("<","&lt;")
                .replace(">","&gt;"))

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')
    parts.append(f'<text x="{margin_x}" y="{margin_y-20}" font-family="Inter,Arial" font-size="18" font-weight="600">Berlin U-Bahn — ride every line once (schematic)</text>')

    # Draw pale backbone
    for i in range(len(stations)-1):
        x1,y1 = coords[i]
        x2,y2 = coords[i+1]
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#E0E0E0" stroke-width="10" stroke-linecap="round"/>')

    # Draw colored segments per line
    for a, b, line_code in segment_spans:
        if b <= a:
            continue
        for i in range(a, b):
            x1,y1 = coords[i]
            x2,y2 = coords[i+1]
            parts.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="{color_for(line_code)}" stroke-width="6" stroke-linecap="round"/>'
            )
        # label the segment at its midpoint
        mid_i = (a + b) // 2
        mx,my = coords[mid_i]
        parts.append(
            f'<text x="{mx}" y="{my-18}" text-anchor="middle" font-family="Inter,Arial" font-size="12" fill="{color_for(line_code)}">{esc(line_code)}</text>'
        )

    # Station circles + labels (alternate above/below to reduce overlap)
    for i, name in enumerate(stations):
        x,y = coords[i]
        parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="white" stroke="#111" stroke-width="2"/>')
        # Place labels alternately; show "Start" and "Change" cues
        anchor = "middle"
        label_y = y + (18 if i % 2 == 0 else -12)
        label = name
        if i == 0:
            label = f"START: {name}"
        elif i in {span[1] for span in segment_spans}:  # segment end => change point
            label = f"Change @ {name}"
        parts.append(f'<text x="{x}" y="{label_y}" text-anchor="{anchor}" font-family="Inter,Arial" font-size="11">{esc(label)}</text>')

    # Legend
    legend_x = margin_x
    legend_y = rail_y + 40
    dy = 18
    parts.append(f'<text x="{legend_x}" y="{legend_y-12}" font-family="Inter,Arial" font-size="12" font-weight="600">Legend</text>')
    legend_lines = sorted({lc for _,_,lc in segment_spans})
    for i, lc in enumerate(legend_lines):
        y = legend_y + i*dy
        parts.append(f'<rect x="{legend_x}" y="{y-10}" width="18" height="10" fill="{color_for(lc)}"/>')
        parts.append(f'<text x="{legend_x+26}" y="{y-2}" font-family="Inter,Arial" font-size="12">{esc(lc)}</text>')

    parts.append("</svg>")
    svg = "\n".join(parts)

    # Write SVG
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[diagram] Wrote SVG: {path}")

    # Optional PNG (requires cairosvg; install via: uv pip install cairosvg)
    try:
        import cairosvg  # type: ignore
        png_path = path.rsplit(".", 1)[0] + ".png"
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=png_path)
        print(f"[diagram] Wrote PNG: {png_path}")
    except Exception as e:
        # benign if cairosvg not installed
        print(f"[diagram] PNG not produced (cairosvg missing or failed): {e.__class__.__name__}")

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
    # Render
    render_route_diagram(route, "./assets/route.svg")
    render_route_diagram_vertical(route, "./assets/route-vertical.svg")

if __name__ == "__main__":
    main()
