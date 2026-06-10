import pandas as pd
import pulp
import matplotlib.pyplot as plt
import seaborn as sns
from fase_0_network import get_network_data
from fase_2_physics import calculate_velocities_and_times

def solve_milp(G, budget):
    """
    Solves the MILP model for a given budget.
    Returns: status, selected_edges, actual_cost, total_performance
    """
    prob = pulp.LpProblem("Conveyor_Modernization", pulp.LpMinimize)
    
    # Decision variables
    y_vars = {}
    for u, v in G.edges():
        y_vars[(u, v)] = pulp.LpVariable(f"y_{u}_{v}", cat=pulp.LpBinary)
        
    # Objective Function
    objective_terms = []
    for u, v, data in G.edges(data=True):
        Q_a = data['Q_a']
        T_a_0 = data['T_a_0']
        T_a_1 = data['T_a_1']
        
        # T_a_selected = T_a_0 - (T_a_0 - T_a_1) * y_a
        term = Q_a * (T_a_0 - (T_a_0 - T_a_1) * y_vars[(u, v)])
        objective_terms.append(term)
        
    prob += pulp.lpSum(objective_terms), "Global_Performance"
    
    # Budget Constraint
    cost_terms = []
    for u, v, data in G.edges(data=True):
        cost_terms.append(data['c_a'] * y_vars[(u, v)])
        
    prob += pulp.lpSum(cost_terms) <= budget, "Budget_Constraint"
    
    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    
    status = pulp.LpStatus[prob.status]
    
    selected_edges = []
    actual_cost = 0.0
    for u, v in G.edges():
        if pulp.value(y_vars[(u, v)]) == 1.0:
            selected_edges.append((u, v))
            actual_cost += G.edges[u, v]['c_a']
            
    total_performance = pulp.value(prob.objective)
    
    return status, selected_edges, actual_cost, total_performance

def run_optimization():
    G, pos, df_edges, od_pairs = get_network_data()
    
    # Calculate baseline T_a^(0)
    G = calculate_velocities_and_times(G, initial_guess=1.0)
    for u, v, data in G.edges(data=True):
        G.edges[u, v]['T_a_0'] = data['T_a']
        
    # Calculate modernized T_a^(1)
    # Scenario 1: Capacity increases by 30%
    for u, v, data in G.edges(data=True):
        G.edges[u, v]['C_a_mod'] = data['C_a'] * 1.3
        
    G = calculate_velocities_and_times(G, initial_guess=1.0, C_key='C_a_mod')
    for u, v, data in G.edges(data=True):
        G.edges[u, v]['T_a_1'] = data['T_a']
        
    total_cost = sum(data['c_a'] for _, _, data in G.edges(data=True))
    
    # Calculate initial performance (I_0) where all y_a = 0
    I_0 = sum(data['Q_a'] * data['T_a_0'] for _, _, data in G.edges(data=True))
    
    print("--- FASE 3: Binary Optimization Model ---")
    B_0 = 0.3 * total_cost
    status, selected, actual_cost, I_star = solve_milp(G, B_0)
    
    print(f"Total Modernization Cost (100%): ${total_cost:.2f}")
    print(f"Base Budget B_0 (30%): ${B_0:.2f}")
    print(f"Status: {status}")
    print(f"Selected Conveyors ({len(selected)}): {selected}")
    print(f"Actual Money Spent: ${actual_cost:.2f}")
    print(f"Baseline Performance (I_0): {I_0:.2f}")
    print(f"Optimized Performance (I_*): {I_star:.2f}")
    
    pct_improvement = ((I_0 - I_star) / I_0) * 100
    print(f"Percentage Improvement: {pct_improvement:.2f}%\n")
    
    print("--- FASE 4: Budget Sensitivity Analysis ---")
    results = []
    
    # 10% to 100% in steps of 10%
    percentages = [p / 10.0 for p in range(1, 11)]
    for p in percentages:
        B = p * total_cost
        status, selected, cost, I_opt = solve_milp(G, B)
        imp = ((I_0 - I_opt) / I_0) * 100
        
        results.append({
            'Budget %': int(p * 100),
            'Budget ($)': B,
            'Modernized Belts': len(selected),
            'Actual Cost Spent ($)': cost,
            'Performance Index': I_opt,
            'Improvement (%)': imp
        })
        
    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))
    
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    sns.lineplot(data=df_results, x='Budget %', y='Improvement (%)', marker='o', linewidth=2)
    plt.title("Budget vs. Global Performance Improvement", fontsize=14)
    plt.xlabel("Available Budget (% of Total Cost)", fontsize=12)
    plt.ylabel("Performance Improvement (%)", fontsize=12)
    plt.xticks(df_results['Budget %'])
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('budget_sensitivity.png', dpi=300)
    print("\nSaved sensitivity plot to 'budget_sensitivity.png'.")

if __name__ == "__main__":
    run_optimization()
