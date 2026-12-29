import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from src.inventory_policy import compute_inventory_policy_table, get_z_score

def simulate_store_item_inventory(
    daily_demand_series: np.ndarray,
    lead_time_days: int,
    reorder_point: float,
    order_quantity: float,
    initial_inventory: float,
    daily_holding_cost: float,
    order_cost: float,
    stockout_penalty: float
) -> Dict[str, Any]:
    """
    Simulates daily discrete-event inventory replenishment for a single store-item pair.
    """
    num_days = len(daily_demand_series)
    
    # State tracking arrays
    on_hand = np.zeros(num_days, dtype=float)
    sales = np.zeros(num_days, dtype=float)
    unmet_demand = np.zeros(num_days, dtype=float)
    orders_placed = np.zeros(num_days, dtype=float)
    order_arrivals = np.zeros(num_days, dtype=float)
    inventory_position = np.zeros(num_days, dtype=float)
    
    # In-transit order pipeline: list of (day_arrival, quantity)
    pipeline: List[Tuple[int, float]] = []
    
    current_on_hand = float(initial_inventory)
    
    for t in range(num_days):
        # 1. Receive incoming shipments scheduled for day t
        arrived_today = 0.0
        remaining_pipeline = []
        for arrival_day, qty in pipeline:
            if arrival_day <= t:
                arrived_today += qty
            else:
                remaining_pipeline.append((arrival_day, qty))
        pipeline = remaining_pipeline
        
        current_on_hand += arrived_today
        order_arrivals[t] = arrived_today
        
        # 2. Customer Demand realization
        demand_t = daily_demand_series[t]
        fulfilled = min(current_on_hand, demand_t)
        lost = max(0.0, demand_t - current_on_hand)
        
        current_on_hand -= fulfilled
        sales[t] = fulfilled
        unmet_demand[t] = lost
        on_hand[t] = current_on_hand
        
        # 3. Calculate Inventory Position (On-Hand + In-Transit)
        in_transit_qty = sum(qty for _, qty in pipeline)
        ip_t = current_on_hand + in_transit_qty
        inventory_position[t] = ip_t
        
        # 4. Review & Reorder Decision
        if ip_t <= reorder_point:
            order_qty = max(1.0, float(order_quantity))
            arrival_day = t + int(lead_time_days)
            pipeline.append((arrival_day, order_qty))
            orders_placed[t] = order_qty
            
    # Financial metrics
    total_holding_cost = float(np.sum(on_hand * daily_holding_cost))
    num_orders = int(np.sum(orders_placed > 0))
    total_order_cost = float(num_orders * order_cost)
    total_stockout_penalty = float(np.sum(unmet_demand * stockout_penalty))
    total_cost = total_holding_cost + total_order_cost + total_stockout_penalty
    
    # Operational metrics
    total_demand = float(np.sum(daily_demand_series))
    total_sales = float(np.sum(sales))
    fill_rate = float((total_sales / (total_demand + 1e-8)) * 100.0)
    stockout_days = int(np.sum(unmet_demand > 0))
    cycle_service_level = float(((num_days - stockout_days) / num_days) * 100.0)
    avg_inventory = float(np.mean(on_hand))
    
    return {
        'total_cost': total_cost,
        'holding_cost': total_holding_cost,
        'ordering_cost': total_order_cost,
        'stockout_cost': total_stockout_penalty,
        'fill_rate_pct': fill_rate,
        'service_level_pct': cycle_service_level,
        'stockout_days': stockout_days,
        'num_orders': num_orders,
        'avg_on_hand': avg_inventory,
        'total_demand': total_demand,
        'total_sales': total_sales,
        'total_lost_sales': float(np.sum(unmet_demand)),
        'time_series': {
            'on_hand': on_hand,
            'demand': daily_demand_series,
            'sales': sales,
            'unmet_demand': unmet_demand,
            'orders_placed': orders_placed,
            'order_arrivals': order_arrivals,
            'inventory_position': inventory_position
        }
    }

def run_policy_comparison_simulation(
    forecast_eval_df: pd.DataFrame,
    items_df: pd.DataFrame,
    service_level_pct: float = 95.0
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Runs full 90-day simulation comparing:
    1. Naive Policy (Fixed 3-day buffer ROP, fixed 7-day batch EOQ)
    2. Optimized Policy (ML Forecast-based ROP + EOQ at target Service Level)
    """
    # Build policy parameters
    opt_policy_df = compute_inventory_policy_table(items_df, forecast_eval_df, service_level_pct)
    
    # Middle policy: same safety stock and EOQ rules, but with the simple day-of-week forecast
    simple_policy_df = compute_inventory_policy_table(
        items_df, forecast_eval_df, service_level_pct,
        forecast_col='pred_naive_dow_mean', rmse_col='val_rmse_naive'
    )
    
    naive_results_list = []
    opt_results_list = []
    simple_results_list = []
    
    # Store aggregated timeseries for visualization
    dates = sorted(forecast_eval_df['date'].unique())
    num_days = len(dates)
    
    daily_agg_naive = {
        'date': dates,
        'on_hand': np.zeros(num_days),
        'demand': np.zeros(num_days),
        'sales': np.zeros(num_days),
        'stockouts': np.zeros(num_days)
    }
    
    daily_agg_opt = {
        'date': dates,
        'on_hand': np.zeros(num_days),
        'demand': np.zeros(num_days),
        'sales': np.zeros(num_days),
        'stockouts': np.zeros(num_days)
    }
    
    # Group by store and item
    grouped = forecast_eval_df.groupby(['store', 'item'])
    
    for (store_id, item_id), group in grouped:
        group_sorted = group.sort_values('date')
        demand_arr = group_sorted['sales'].values
        
        # Item metadata
        item_row = items_df[items_df['item_id'] == item_id].iloc[0]
        lead_time = int(item_row['lead_time_days'])
        daily_h = float(item_row['daily_holding_cost'])
        order_s = float(item_row['order_cost'])
        penalty_p = float(item_row['stockout_penalty'])
        
        # Policy parameters for Optimized
        opt_row = opt_policy_df[(opt_policy_df['store'] == store_id) & (opt_policy_df['item'] == item_id)].iloc[0]
        opt_rop = opt_row['reorder_point']
        opt_eoq = opt_row['eoq']
        
        # Naive Policy parameters (rule-of-thumb: ROP = 3 days demand, EOQ = 7 days demand)
        hist_mean = max(1.0, float(group_sorted['pred_naive_dow_mean'].mean()))
        naive_rop = np.ceil(hist_mean * lead_time + hist_mean * 2.0) # Arbitrary 2-day buffer
        naive_eoq = np.ceil(hist_mean * 7.0) # 1-week order batch
        
        init_stock = max(opt_rop, naive_rop)
        
        # Run Naive
        res_naive = simulate_store_item_inventory(
            daily_demand_series=demand_arr,
            lead_time_days=lead_time,
            reorder_point=naive_rop,
            order_quantity=naive_eoq,
            initial_inventory=init_stock,
            daily_holding_cost=daily_h,
            order_cost=order_s,
            stockout_penalty=penalty_p
        )
        res_naive_summary = {
            'store': store_id, 'item': item_id, 'policy': 'Naive Baseline',
            'rop': naive_rop, 'order_qty': naive_eoq,
            **{k: v for k, v in res_naive.items() if k != 'time_series'}
        }
        naive_results_list.append(res_naive_summary)
        
        # Run Optimized
        res_opt = simulate_store_item_inventory(
            daily_demand_series=demand_arr,
            lead_time_days=lead_time,
            reorder_point=opt_rop,
            order_quantity=opt_eoq,
            initial_inventory=init_stock,
            daily_holding_cost=daily_h,
            order_cost=order_s,
            stockout_penalty=penalty_p
        )
        res_opt_summary = {
            'store': store_id, 'item': item_id, 'policy': 'Optimized (ML+EOQ)',
            'rop': opt_rop, 'order_qty': opt_eoq,
            **{k: v for k, v in res_opt.items() if k != 'time_series'}
        }
        opt_results_list.append(res_opt_summary)
        
        # Run simple forecast + EOQ
        simple_row = simple_policy_df[(simple_policy_df['store'] == store_id) & (simple_policy_df['item'] == item_id)].iloc[0]
        res_simple = simulate_store_item_inventory(
            daily_demand_series=demand_arr,
            lead_time_days=lead_time,
            reorder_point=simple_row['reorder_point'],
            order_quantity=simple_row['eoq'],
            initial_inventory=init_stock,
            daily_holding_cost=daily_h,
            order_cost=order_s,
            stockout_penalty=penalty_p
        )
        simple_results_list.append({
            'store': store_id, 'item': item_id, 'policy': 'Simple forecast + EOQ',
            'rop': simple_row['reorder_point'], 'order_qty': simple_row['eoq'],
            **{k: v for k, v in res_simple.items() if k != 'time_series'}
        })
        
        # Aggregate time series
        daily_agg_naive['on_hand'] += res_naive['time_series']['on_hand']
        daily_agg_naive['demand'] += res_naive['time_series']['demand']
        daily_agg_naive['sales'] += res_naive['time_series']['sales']
        daily_agg_naive['stockouts'] += res_naive['time_series']['unmet_demand']
        
        daily_agg_opt['on_hand'] += res_opt['time_series']['on_hand']
        daily_agg_opt['demand'] += res_opt['time_series']['demand']
        daily_agg_opt['sales'] += res_opt['time_series']['sales']
        daily_agg_opt['stockouts'] += res_opt['time_series']['unmet_demand']
        
    naive_df = pd.DataFrame(naive_results_list)
    opt_df = pd.DataFrame(opt_results_list)
    
    # Financial Comparison Summary Table
    metrics_comp = pd.DataFrame([
        {
            'Policy': 'Naive Baseline (Fixed Heuristic)',
            'Total Cost ($)': round(naive_df['total_cost'].sum(), 2),
            'Holding Cost ($)': round(naive_df['holding_cost'].sum(), 2),
            'Ordering Cost ($)': round(naive_df['ordering_cost'].sum(), 2),
            'Stockout Penalty ($)': round(naive_df['stockout_cost'].sum(), 2),
            'Fill Rate (%)': round((naive_df['total_sales'].sum() / naive_df['total_demand'].sum()) * 100, 2),
            'Cycle Service Level (%)': round(naive_df['service_level_pct'].mean(), 2),
            'Total Stockout Units': int(naive_df['total_lost_sales'].sum()),
            'Avg Daily On-Hand Inventory': round(naive_df['avg_on_hand'].sum(), 1)
        },
        {
            'Policy': f'Optimized Policy (LightGBM + EOQ @ {service_level_pct}% SL)',
            'Total Cost ($)': round(opt_df['total_cost'].sum(), 2),
            'Holding Cost ($)': round(opt_df['holding_cost'].sum(), 2),
            'Ordering Cost ($)': round(opt_df['ordering_cost'].sum(), 2),
            'Stockout Penalty ($)': round(opt_df['stockout_cost'].sum(), 2),
            'Fill Rate (%)': round((opt_df['total_sales'].sum() / opt_df['total_demand'].sum()) * 100, 2),
            'Cycle Service Level (%)': round(opt_df['service_level_pct'].mean(), 2),
            'Total Stockout Units': int(opt_df['total_lost_sales'].sum()),
            'Avg Daily On-Hand Inventory': round(opt_df['avg_on_hand'].sum(), 1)
        }
    ])
    
    simple_df = pd.DataFrame(simple_results_list)
    metrics_comp.loc[2] = {
        'Policy': f'Simple forecast + EOQ @ {service_level_pct}% SL',
        'Total Cost ($)': round(simple_df['total_cost'].sum(), 2),
        'Holding Cost ($)': round(simple_df['holding_cost'].sum(), 2),
        'Ordering Cost ($)': round(simple_df['ordering_cost'].sum(), 2),
        'Stockout Penalty ($)': round(simple_df['stockout_cost'].sum(), 2),
        'Fill Rate (%)': round((simple_df['total_sales'].sum() / simple_df['total_demand'].sum()) * 100, 2),
        'Cycle Service Level (%)': round(simple_df['service_level_pct'].mean(), 2),
        'Total Stockout Units': int(simple_df['total_lost_sales'].sum()),
        'Avg Daily On-Hand Inventory': round(simple_df['avg_on_hand'].sum(), 1)
    }
    
    # Calculate Savings & Delta
    naive_cost = metrics_comp.loc[0, 'Total Cost ($)']
    opt_cost = metrics_comp.loc[1, 'Total Cost ($)']
    savings_dollars = naive_cost - opt_cost
    savings_pct = (savings_dollars / naive_cost) * 100.0 if naive_cost > 0 else 0.0
    
    comparison_meta = {
        'savings_dollars': round(savings_dollars, 2),
        'savings_pct': round(savings_pct, 2),
        'daily_agg_naive': pd.DataFrame(daily_agg_naive),
        'daily_agg_opt': pd.DataFrame(daily_agg_opt)
    }
    
    detailed_df = pd.concat([naive_df, opt_df, simple_df], ignore_index=True)
    return metrics_comp, detailed_df, comparison_meta

def evaluate_service_level_cost_frontier(
    forecast_eval_df: pd.DataFrame,
    items_df: pd.DataFrame,
    service_levels: List[float] = [80.0, 85.0, 90.0, 92.0, 95.0, 97.0, 98.0, 99.0, 99.5]
) -> pd.DataFrame:
    """
    Evaluates total inventory operating cost across different service levels to identify
    the cost-minimizing optimal service level frontier.
    """
    frontier_results = []
    
    for sl in service_levels:
        comp_summary, _, _ = run_policy_comparison_simulation(forecast_eval_df, items_df, service_level_pct=sl)
        opt_row = comp_summary.iloc[1]
        
        frontier_results.append({
            'Target Service Level (%)': sl,
            'Total Cost ($)': opt_row['Total Cost ($)'],
            'Holding Cost ($)': opt_row['Holding Cost ($)'],
            'Ordering Cost ($)': opt_row['Ordering Cost ($)'],
            'Stockout Cost ($)': opt_row['Stockout Penalty ($)'],
            'Achieved Fill Rate (%)': opt_row['Fill Rate (%)'],
            'Achieved Cycle SL (%)': opt_row['Cycle Service Level (%)'],
            'Total Stockout Units': opt_row['Total Stockout Units']
        })
        
    frontier_df = pd.DataFrame(frontier_results)
    return frontier_df

if __name__ == "__main__":
    print("Simulation module loaded successfully.")
