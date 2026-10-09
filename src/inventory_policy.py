import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Any

def get_z_score(service_level_pct: float) -> float:
    """
    Returns the Z-score for a given cycle service level (e.g., 95.0 -> 1.64485).
    """
    sl_fraction = service_level_pct / 100.0
    sl_fraction = min(max(sl_fraction, 0.50), 0.9999) # Clip between 50% and 99.99%
    return float(norm.ppf(sl_fraction))

def calculate_safety_stock(
    demand_std: float,
    lead_time_days: float,
    service_level_pct: float = 95.0,
    lead_time_std: float = 0.0,
    mean_daily_demand: float = 0.0
) -> float:
    """
    Calculates the Safety Stock (SS) buffer needed to cover demand & lead-time uncertainties:
    SS = Z * sqrt( L * sigma_D^2 + D^2 * sigma_L^2 )
    If lead time is deterministic (sigma_L = 0):
    SS = Z * sigma_D * sqrt(L)
    """
    z = get_z_score(service_level_pct)
    
    if lead_time_std > 0 and mean_daily_demand > 0:
        combined_variance = (lead_time_days * (demand_std ** 2)) + ((mean_daily_demand ** 2) * (lead_time_std ** 2))
        sigma_lead_time_demand = np.sqrt(max(0, combined_variance))
    else:
        sigma_lead_time_demand = demand_std * np.sqrt(max(1.0, lead_time_days))
        
    safety_stock = z * sigma_lead_time_demand
    return float(max(0.0, safety_stock))

def calculate_reorder_point(
    mean_daily_demand: float,
    lead_time_days: float,
    safety_stock: float
) -> float:
    """
    Calculates Reorder Point (ROP):
    ROP = (Mean Daily Demand * Lead Time) + Safety Stock
    """
    lead_time_demand = mean_daily_demand * lead_time_days
    rop = lead_time_demand + safety_stock
    return float(max(0.0, rop))

def calculate_eoq(
    annual_demand: float,
    order_cost_s: float,
    annual_holding_cost_h: float
) -> float:
    """
    Calculates Economic Order Quantity (EOQ):
    EOQ = sqrt( (2 * D * S) / H )
    """
    if annual_holding_cost_h <= 0 or annual_demand <= 0 or order_cost_s <= 0:
        return 1.0
    eoq = np.sqrt((2.0 * annual_demand * order_cost_s) / annual_holding_cost_h)
    return float(max(1.0, eoq))

def compute_inventory_policy_table(
    items_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    service_level_pct: float = 95.0
) -> pd.DataFrame:
    """
    Builds a full store-item inventory policy configuration table:
    - Target Service Level (SL)
    - Z-Score
    - Lead Time Demand
    - Safety Stock (SS)
    - Reorder Point (ROP)
    - Economic Order Quantity (EOQ)
    - Max Inventory Level (ROP + EOQ)
    """
    # Calculate store-item forecast daily statistics over holdout
    stats = forecast_df.groupby(['store', 'item']).agg(
        forecast_mean_demand=('pred_lightgbm', 'mean'),
        forecast_rmse=('pred_lightgbm', lambda p: np.sqrt(np.mean((forecast_df.loc[p.index, 'sales'] - p) ** 2))),
        actual_mean_demand=('sales', 'mean'),
        actual_std_demand=('sales', 'std')
    ).reset_index()
    
    # Merge item parameters
    merged = stats.merge(items_df, left_on='item', right_on='item_id', how='left')
    
    # Z score for target service level
    z = get_z_score(service_level_pct)
    
    # Calculate SS using forecast residual standard deviation (RMSE)
    merged['lead_time_demand'] = merged['forecast_mean_demand'] * merged['lead_time_days']
    merged['sigma_lead_time'] = merged['forecast_rmse'] * np.sqrt(merged['lead_time_days'])
    merged['safety_stock'] = np.ceil(z * merged['sigma_lead_time'])
    merged['reorder_point'] = np.ceil(merged['lead_time_demand'] + merged['safety_stock'])
    
    # Calculate EOQ
    annual_demand = merged['forecast_mean_demand'] * 365.0
    annual_holding_cost = merged['daily_holding_cost'] * 365.0
    
    merged['eoq'] = np.ceil(
        np.sqrt((2.0 * annual_demand * merged['order_cost']) / np.maximum(0.01, annual_holding_cost))
    )
    
    # Safety guardrails
    merged['safety_stock'] = np.maximum(1, merged['safety_stock']).astype(int)
    merged['reorder_point'] = np.maximum(1, merged['reorder_point']).astype(int)
    merged['eoq'] = np.maximum(1, merged['eoq']).astype(int)
    merged['max_inventory'] = merged['reorder_point'] + merged['eoq']
    merged['target_service_level'] = service_level_pct
    
    return merged

if __name__ == "__main__":
    print("Testing inventory policy formulas:")
    ss = calculate_safety_stock(demand_std=5.2, lead_time_days=7, service_level_pct=95.0)
    rop = calculate_reorder_point(mean_daily_demand=25.0, lead_time_days=7, safety_stock=ss)
    eoq = calculate_eoq(annual_demand=25.0*365, order_cost_s=50.0, annual_holding_cost_h=2.5)
    print(f"Service Level: 95% -> SS: {ss:.1f}, ROP: {rop:.1f}, EOQ: {eoq:.1f}")
