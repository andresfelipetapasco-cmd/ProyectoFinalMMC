import math
import heapq
import time
import random
import pandas as pd
import networkx as nx
from fase_0_network import get_network_data

def euclidean_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def dijkstra(G, start, target):
    """
    Dijkstra's algorithm from scratch using heapq.
    Returns: path, total_length, nodes_expanded
    """
    queue = [(0.0, start)]
    distances = {node: float('inf') for node in G.nodes()}
    distances[start] = 0.0
    previous_nodes = {node: None for node in G.nodes()}
    expanded = 0
    
    while queue:
        current_distance, current_node = heapq.heappop(queue)
        expanded += 1
        
        if current_node == target:
            break
            
        if current_distance > distances[current_node]:
            continue
            
        for neighbor in G.successors(current_node):
            weight = G.edges[current_node, neighbor]['L_a']
            distance = current_distance + weight
            
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                previous_nodes[neighbor] = current_node
                heapq.heappush(queue, (distance, neighbor))
                
    path = []
    curr = target
    while curr is not None:
        path.insert(0, curr)
        curr = previous_nodes[curr]
        
    if len(path) == 1 and start != target:
        return [], float('inf'), expanded # No path found
        
    return path, distances[target], expanded

def astar(G, pos, start, target):
    """
    A* algorithm from scratch using heapq.
    Returns: path, total_length, nodes_expanded
    """
    queue = [(0.0, 0.0, start)] # (f_score, g_score, node)
    g_scores = {node: float('inf') for node in G.nodes()}
    g_scores[start] = 0.0
    previous_nodes = {node: None for node in G.nodes()}
    expanded = 0
    
    target_pos = pos[target]
    
    while queue:
        f_curr, g_curr, current_node = heapq.heappop(queue)
        expanded += 1
        
        if current_node == target:
            break
            
        if g_curr > g_scores[current_node]:
            continue
            
        for neighbor in G.successors(current_node):
            weight = G.edges[current_node, neighbor]['L_a']
            tentative_g = g_curr + weight
            
            if tentative_g < g_scores[neighbor]:
                g_scores[neighbor] = tentative_g
                previous_nodes[neighbor] = current_node
                h = euclidean_dist(pos[neighbor], target_pos)
                f = tentative_g + h
                heapq.heappush(queue, (f, tentative_g, neighbor))
                
    path = []
    curr = target
    while curr is not None:
        path.insert(0, curr)
        curr = previous_nodes[curr]
        
    if len(path) == 1 and start != target:
        return [], float('inf'), expanded
        
    return path, g_scores[target], expanded

def complexity_simulation(seed=42):
    """
    Empirical complexity simulation.
    Generates random strongly connected graphs and benchmarks algorithms.
    """
    random.seed(seed)
    sizes = [20, 40, 80, 160, 320]
    results = []
    
    for V in sizes:
        E = 2 * V
        # Generate random strongly connected graph
        # Start with a cycle to ensure strong connectivity
        G = nx.DiGraph()
        nodes = list(range(V))
        G.add_nodes_from(nodes)
        
        pos = {n: (random.uniform(0, 100), random.uniform(0, 100)) for n in nodes}
        
        cycle_edges = [(nodes[i], nodes[(i+1)%V]) for i in range(V)]
        G.add_edges_from(cycle_edges)
        
        all_edges = set(cycle_edges)
        while len(all_edges) < E:
            u, v = random.choice(nodes), random.choice(nodes)
            if u != v and (u, v) not in all_edges:
                all_edges.add((u, v))
                G.add_edge(u, v)
                
        for u, v in G.edges():
            G.edges[u, v]['L_a'] = euclidean_dist(pos[u], pos[v])
            
        # Benchmark 10 random pairs
        dijkstra_times = []
        astar_times = []
        dijkstra_exp = []
        astar_exp = []
        
        for _ in range(10):
            start, target = random.sample(nodes, 2)
            
            t0 = time.perf_counter()
            _, _, exp_d = dijkstra(G, start, target)
            t1 = time.perf_counter()
            dijkstra_times.append((t1 - t0) * 1000)
            dijkstra_exp.append(exp_d)
            
            t0 = time.perf_counter()
            _, _, exp_a = astar(G, pos, start, target)
            t1 = time.perf_counter()
            astar_times.append((t1 - t0) * 1000)
            astar_exp.append(exp_a)
            
        results.append({
            '|V|': V,
            '|E|': len(G.edges()),
            'Dijkstra Time (ms)': sum(dijkstra_times)/10,
            'A* Time (ms)': sum(astar_times)/10,
            'Dijkstra Expanded': sum(dijkstra_exp)/10,
            'A* Expanded': sum(astar_exp)/10
        })
        
    return pd.DataFrame(results)

def run_routing_analysis():
    G, pos, df_edges, od_pairs = get_network_data()
    
    print("--- FASE 1: Routing & Shortest Paths ---")
    results = []
    
    for start, target in od_pairs:
        t0 = time.perf_counter()
        path_d, len_d, exp_d = dijkstra(G, start, target)
        t1 = time.perf_counter()
        time_d = (t1 - t0) * 1000
        
        t0 = time.perf_counter()
        path_a, len_a, exp_a = astar(G, pos, start, target)
        t1 = time.perf_counter()
        time_a = (t1 - t0) * 1000
        
        results.append({
            'O-D Pair': f"{start}->{target}",
            'Alg': 'Dijkstra',
            'Route': str(path_d),
            'Length': round(len_d, 2),
            'Expanded': exp_d,
            'Time(ms)': round(time_d, 4)
        })
        results.append({
            'O-D Pair': f"{start}->{target}",
            'Alg': 'A*',
            'Route': str(path_a),
            'Length': round(len_a, 2),
            'Expanded': exp_a,
            'Time(ms)': round(time_a, 4)
        })
        
    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))
    
    print("\n--- Empirical Complexity Simulation ---")
    df_sim = complexity_simulation()
    print(df_sim.to_string(index=False))

if __name__ == "__main__":
    run_routing_analysis()
