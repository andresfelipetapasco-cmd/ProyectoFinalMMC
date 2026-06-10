import networkx as nx
import math
import random
import pandas as pd

def get_network_data(seed=42):
    """
    Generates the base manufacturing plant network topology.
    Returns: G (DiGraph), pos (dict), df_edges (DataFrame), od_pairs (list)
    """
    random.seed(seed)
    
    G = nx.DiGraph()
    
    # 1. 16 Nodes in 4 zones
    node_data = {
        0: {"zone": "Reception", "pos": (0, 0)},
        1: {"zone": "Reception", "pos": (0, 15)},
        2: {"zone": "Reception", "pos": (10, 5)},
        3: {"zone": "Reception", "pos": (10, 20)},
        
        4: {"zone": "Processing", "pos": (30, -5)},
        5: {"zone": "Processing", "pos": (30, 10)},
        6: {"zone": "Processing", "pos": (40, 0)},
        7: {"zone": "Processing", "pos": (40, 25)},
        8: {"zone": "Processing", "pos": (50, 15)},
        
        9: {"zone": "Inspection", "pos": (70, 0)},
        10: {"zone": "Inspection", "pos": (70, 20)},
        11: {"zone": "Inspection", "pos": (80, 10)},
        
        12: {"zone": "Packaging", "pos": (100, -5)},
        13: {"zone": "Packaging", "pos": (100, 10)},
        14: {"zone": "Packaging", "pos": (110, 20)},
        15: {"zone": "Packaging", "pos": (110, 5)}
    }
    
    for n, data in node_data.items():
        G.add_node(n, zone=data["zone"], pos=data["pos"])
        
    pos = {n: data["pos"] for n, data in node_data.items()}
    
    # 2. Critical O-D pairs
    od_pairs = [
        (0, 15),  # Reception to Packaging
        (1, 14),  # Reception to Packaging
        (4, 9),   # Processing to Inspection
        (6, 12)   # Processing to Packaging
    ]
    
    def euclidean_dist(p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    # Base cycle to ensure strong connectivity
    cycle_edges = [
        (0, 4), (4, 9), (9, 12), (12, 1), 
        (1, 5), (5, 10), (10, 13), (13, 2),
        (2, 6), (6, 11), (11, 14), (14, 3),
        (3, 7), (7, 11), (14, 8), (8, 0),
        (15, 0)
    ]
    
    # Extra edges to reach at least 35 edges and improve routing
    extra_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 8), (8, 4),
        (9, 10), (10, 11), (11, 9),
        (12, 13), (13, 14), (14, 15), (15, 12),
        (5, 0), (10, 4), (13, 9), (7, 2), (11, 5)
    ]
    
    all_edges = list(set(cycle_edges + extra_edges))
    
    # Add some random edges if we don't have 35
    nodes = list(G.nodes())
    while len(all_edges) < 35:
        u = random.choice(nodes)
        v = random.choice(nodes)
        if u != v and (u, v) not in all_edges:
            all_edges.append((u, v))
            
    edge_records = []
            
    for u, v in all_edges:
        dist = euclidean_dist(pos[u], pos[v])
        
        # Scale to 10 <= L_a <= 80
        # If distance is too small, make it 10.
        # If distance is too large, we can mathematically scale or cap it.
        # The instructions say "scaled so that 10 <= L_a <= 80".
        L_a = dist
        if L_a < 10:
            L_a = 10.0 + random.uniform(0, 5)
        elif L_a > 80:
            L_a = 80.0 - random.uniform(0, 5)
            
        C_a = random.randint(20, 100)
        Q_a = random.uniform(0.3 * C_a, 0.85 * C_a)
        c_a = 50 * L_a + 20 * C_a
        
        G.add_edge(u, v, L_a=L_a, C_a=C_a, Q_a=Q_a, c_a=c_a)
        
        edge_records.append({
            'u': u,
            'v': v,
            'L_a': L_a,
            'C_a': C_a,
            'Q_a': Q_a,
            'c_a': c_a
        })
        
    # Verify strongly connected
    if not nx.is_strongly_connected(G):
        raise ValueError("Generated graph is not strongly connected.")
        
    df_edges = pd.DataFrame(edge_records)
    
    return G, pos, df_edges, od_pairs

if __name__ == "__main__":
    G, pos, df_edges, od_pairs = get_network_data()
    print("--- FASE 0: Base Network Topology ---")
    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")
    print(f"Is Strongly Connected: {nx.is_strongly_connected(G)}")
    print("\nSample Edges:")
    print(df_edges.head())
