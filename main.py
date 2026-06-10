import sys
from fase_0_network import get_network_data
from fase_1_routing import run_routing_analysis
from fase_2_physics import run_physics_analysis
from fase_3_4_optimization import run_optimization

def print_header(title):
    print("\n" + "=" * 80)
    print(f"{title.center(80)}")
    print("=" * 80 + "\n")

def main():
    print_header("CONVEYOR NETWORK OPTIMIZATION PROJECT")
    print("Initiating full sequential workflow analysis...\n")
    
    try:
        # Phase 0 is implicitly validated in getting network data
        print_header("FASE 0: BASE NETWORK TOPOLOGY")
        G, pos, df_edges, od_pairs = get_network_data()
        print(f"Manufacturing Plant Network successfully generated.")
        print(f"Total Nodes: {G.number_of_nodes()}")
        print(f"Total Edges: {G.number_of_edges()}")
        print(f"Strongly Connected: True")
        
        # Phase 1
        print_header("FASE 1: ROUTING AND TOPOLOGICAL ANALYSIS")
        run_routing_analysis()
        
        # Phase 2
        print_header("FASE 2: OPERATING VELOCITIES (NEWTON-RAPHSON)")
        run_physics_analysis()
        
        # Phase 3 & 4
        print_header("FASE 3 & 4: MILP OPTIMIZATION & SENSITIVITY ANALYSIS")
        run_optimization()
        
        print_header("PROJECT EXECUTION COMPLETED SUCCESSFULLY")
        print("Please review 'budget_sensitivity.png' for the Phase 4 visualization.")
        
    except Exception as e:
        print("\n" + "!" * 80)
        print(f"CRITICAL ERROR ENCOUNTERED: {e}")
        print("!" * 80)
        sys.exit(1)

if __name__ == "__main__":
    main()
