import math
import pandas as pd
from fase_0_network import get_network_data

def newton_raphson_velocity(Q_a, C_a, v_initial=1.0, max_iter=100, tol=1e-6):
    """
    Solves for effective velocity v_a using the Newton-Raphson method.
    """
    v_ref = 1.0
    v_mix = 3.0
    gamma = 0.4
    rho_a = Q_a / C_a
    
    v_a = v_initial
    iterations = 0
    error = float('inf')
    
    while iterations < max_iter:
        # Evaluate f(v_a)
        f_val = v_a + gamma * v_ref * math.log(1 + v_a / v_ref) - v_mix * (1 - rho_a**2)
        
        error = abs(f_val)
        if error < tol:
            break
            
        # Evaluate f'(v_a)
        # f'(v_a) = 1 + gamma / (1 + v_a / v_ref)
        f_prime = 1 + gamma / (1 + v_a / v_ref)
        
        # Update v_a
        v_a = v_a - f_val / f_prime
        
        # Safeguard: ensure v_a > 0
        if v_a <= 0:
            v_a = 0.01
            
        iterations += 1
        
    return v_a, iterations, error

def calculate_velocities_and_times(G, initial_guess=1.0, C_key='C_a', Q_key='Q_a'):
    """
    Calculates the final travel time T_a = L_a / v_a for each edge.
    Updates the graph edges with v_a and T_a.
    """
    for u, v, data in G.edges(data=True):
        Q_a = data[Q_key]
        C_a = data[C_key]
        L_a = data['L_a']
        
        v_a, iters, err = newton_raphson_velocity(Q_a, C_a, v_initial=initial_guess)
        T_a = L_a / v_a
        
        G.edges[u, v]['v_a'] = v_a
        G.edges[u, v]['T_a'] = T_a
        
    return G

def run_physics_analysis():
    G, pos, df_edges, od_pairs = get_network_data()
    
    print("--- FASE 2: Operating Velocities (Newton-Raphson) ---")
    
    initial_guesses = [0.2, 1.0, 5.0]
    results = []
    
    for guess in initial_guesses:
        for u, v, data in G.edges(data=True):
            Q_a = data['Q_a']
            C_a = data['C_a']
            L_a = data['L_a']
            
            v_a, iters, err = newton_raphson_velocity(Q_a, C_a, v_initial=guess)
            T_a = L_a / v_a
            
            results.append({
                'Edge': f"{u}->{v}",
                'v^(0)': guess,
                'v_a': round(v_a, 4),
                'T_a': round(T_a, 4),
                'Iterations': iters,
                'Error': err
            })
            
    df_results = pd.DataFrame(results)
    
    # Display summary for a few edges to show sensitivity
    print("Sensitivity Analysis Summary (Sample Edges):")
    edges_to_show = list(G.edges())[:3]
    for e in edges_to_show:
        edge_str = f"{e[0]}->{e[1]}"
        print(df_results[df_results['Edge'] == edge_str].to_string(index=False))
        print("-" * 40)

if __name__ == "__main__":
    run_physics_analysis()
