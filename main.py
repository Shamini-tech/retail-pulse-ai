import os
import time
import pandas as pd
import numpy as np
from src.data_generator import generate_retail_demand_data
from src.eda_segmentation import get_combined_abc_xyz_matrix
from src.forecasting import run_all_forecasting_models
from src.inventory_policy import compute_inventory_policy_table
from src.simulation import run_policy_comparison_simulation, evaluate_service_level_cost_frontier

def run_end_to_end_pipeline():
    print("=" * 80)
    print("RETAIL DEMAND FORECASTING & INVENTORY OPTIMIZATION PIPELINE")
    print("=" * 80)
    
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    start_time = time.time()
    
    # 1. Data Generation / Ingestion
    print("\n[Step 1/5] Generating 5-Year Retail Demand Dataset (10 Stores x 50 Items)...")
    demand_df, items_df, store_df = generate_retail_demand_data(
        num_stores=10,
        num_items=50,
        start_date="2021-01-01",
        end_date="2025-12-31",
        random_seed=42
    )
    demand_df.to_parquet("data/raw/sales_demand.parquet", index=False)
    items_df.to_csv("data/raw/items_metadata.csv", index=False)
    store_df.to_csv("data/raw/stores_metadata.csv", index=False)
    print(f"-> Generated {len(demand_df):,} daily records across {demand_df['store'].nunique()} stores and {demand_df['item'].nunique()} items.")
    
    # 2. ABC-XYZ Segmentation
    print("\n[Step 2/5] Performing ABC-XYZ Inventory Portfolio Segmentation...")
    segment_matrix = get_combined_abc_xyz_matrix(demand_df, items_df)
    segment_matrix.to_csv("data/processed/abc_xyz_segmentation.csv", index=False)
    print("-> ABC-XYZ Segmentation Breakdown:")
    print(segment_matrix['segment'].value_counts().to_string())
    
    # 3. Time Series Forecasting (90-Day Holdout)
    print("\n[Step 3/5] Training & Evaluating Demand Forecasting Models on 90-Day Holdout...")
    eval_df, metrics_df, lgb_model, feat_imp = run_all_forecasting_models(demand_df, holdout_days=90)
    eval_df.to_parquet("data/processed/forecast_eval_90d.parquet", index=False)
    metrics_df.to_csv("data/processed/forecast_metrics_summary.csv", index=False)
    feat_imp.to_csv("data/processed/feature_importances.csv", index=False)
    
    print("\n-> 90-Day Holdout Model Benchmark Summary:")
    print(metrics_df.to_string(index=False))
    
    # 4. Inventory Policy Formulation (SS, ROP, EOQ)
    print("\n[Step 4/5] Computing Inventory Policies (Safety Stock, ROP, EOQ at 95% Service Level)...")
    policy_df = compute_inventory_policy_table(items_df, eval_df, service_level_pct=95.0)
    policy_df.to_csv("data/processed/inventory_policy_95pct.csv", index=False)
    print(f"-> Generated replenishment parameters for {len(policy_df)} store-item pairs.")
    
    # 5. 90-Day Policy Simulation & Cost Comparison
    print("\n[Step 5/5] Running 90-Day Discrete-Event Inventory Simulation (Naive vs Optimized)...")
    comp_metrics, detailed_sim_df, sim_meta = run_policy_comparison_simulation(
        eval_df, items_df, service_level_pct=95.0
    )
    comp_metrics.to_csv("data/processed/policy_comparison_summary.csv", index=False)
    detailed_sim_df.to_parquet("data/processed/simulation_results_detailed.parquet", index=False)
    
    print("\n" + "=" * 80)
    print("INVENTORY SIMULATION FINANCIAL RESULTS (90-DAY HOLDOUT)")
    print("=" * 80)
    print(comp_metrics.to_string(index=False))
    print("-" * 80)
    print(f"ESTIMATED OPERATING COST SAVINGS: ${sim_meta['savings_dollars']:,.2f} ({sim_meta['savings_pct']:.2f}% Cost Reduction)")
    print("=" * 80)
    
    # 6. Service Level Cost Optimization Curve
    print("\nEvaluating Service Level Cost Optimization Frontier (80% to 99.5% SL)...")
    frontier_df = evaluate_service_level_cost_frontier(eval_df, items_df)
    frontier_df.to_csv("data/processed/service_level_frontier.csv", index=False)
    
    elapsed = time.time() - start_time
    print(f"\nPipeline successfully completed in {elapsed:.1f} seconds! All processed artifacts saved to data/processed/")

if __name__ == "__main__":
    run_end_to_end_pipeline()
