import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_retail_demand_data(
    num_stores: int = 10,
    num_items: int = 50,
    start_date: str = "2021-01-01",
    end_date: str = "2025-12-31",
    random_seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates realistic 5-year daily retail demand data for multiple stores and items.
    Includes:
    - Store tier effects (large flagship vs small local)
    - Item popularity tiers (fast-moving vs slow-moving)
    - Weekly and annual seasonal patterns
    - Price elasticity and promotion spikes
    - Item cost, unit selling price, lead time, and ordering costs metadata
    """
    np.random.seed(random_seed)
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    num_days = len(dates)
    
    # Store profiles (Size tier: 1.0 to 1.8 multiplier)
    store_ids = np.arange(1, num_stores + 1)
    store_tiers = np.random.choice([0.8, 1.0, 1.3, 1.6], size=num_stores, p=[0.2, 0.4, 0.25, 0.15])
    store_df = pd.DataFrame({
        'store_id': store_ids,
        'store_name': [f"Store {i:02d}" for i in store_ids],
        'store_multiplier': store_tiers,
        'region': np.random.choice(['North', 'South', 'East', 'West'], size=num_stores)
    })
    
    # Item profiles (Categories, base prices, costs, lead times, ordering costs)
    categories = ['Beverages', 'Bakery', 'Dairy', 'Produce', 'Personal Care', 'Household', 'Packaged Foods']
    item_ids = np.arange(1, num_items + 1)
    
    item_cats = np.random.choice(categories, size=num_items)
    # Base prices ($2 to $120) with Pareto-like distribution
    base_prices = np.round(np.random.exponential(scale=18, size=num_items) + 2.5, 2)
    # Unit cost is 50% - 75% of unit price (gross margin 25% - 50%)
    cost_ratios = np.random.uniform(0.52, 0.72, size=num_items)
    unit_costs = np.round(base_prices * cost_ratios, 2)
    
    # Base daily sales volume (inverse relation to price, Fast movers vs Slow movers)
    base_demands = np.random.gamma(shape=2.5, scale=12, size=num_items)
    
    # Supplier Lead Times (days: 2 to 14 days)
    lead_times = np.random.choice([2, 3, 5, 7, 10, 14], size=num_items, p=[0.15, 0.25, 0.25, 0.2, 0.1, 0.05])
    # Fixed Order Cost ($25 to $150 per order batch)
    order_costs = np.random.choice([30.0, 50.0, 75.0, 100.0, 150.0], size=num_items)
    # Annual holding cost rate (typically 20% - 30% of unit cost per year)
    holding_cost_annual_rate = 0.25
    daily_holding_costs = np.round((unit_costs * holding_cost_annual_rate) / 365.0, 4)
    # Stockout penalty per unit (lost margin + goodwill penalty, typically 1.5x margin)
    stockout_penalties = np.round((base_prices - unit_costs) * 1.5, 2)
    
    items_df = pd.DataFrame({
        'item_id': item_ids,
        'item_name': [f"Item {i:02d} ({item_cats[i-1][:4].upper()})" for i in item_ids],
        'category': item_cats,
        'unit_price': base_prices,
        'unit_cost': unit_costs,
        'base_daily_demand': base_demands,
        'lead_time_days': lead_times,
        'order_cost': order_costs,
        'daily_holding_cost': daily_holding_costs,
        'stockout_penalty': stockout_penalties
    })
    
    # Calendar features for simulation
    day_of_week = dates.dayofweek.values  # 0=Mon, 6=Sun
    day_of_year = dates.dayofyear.values
    t = np.linspace(0, num_days / 365.25, num_days)
    
    # Weekly seasonality (higher demand on Fri, Sat, Sun)
    dow_multipliers = np.array([0.85, 0.88, 0.92, 0.98, 1.18, 1.35, 1.15])
    
    # Yearly seasonality (summer peak, holiday Q4 peak)
    annual_seasonality = 1.0 + 0.18 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25) + \
                               0.25 * np.exp(-((day_of_year - 350) ** 2) / (2 * 15 ** 2))
    
    # Modest 3% yearly growth trend
    trend = 1.0 + 0.03 * t
    
    records = []
    
    for s_idx, store in store_df.iterrows():
        s_id = int(store['store_id'])
        s_mult = store['store_multiplier']
        
        for i_idx, item in items_df.iterrows():
            itm_id = int(item['item_id'])
            itm_base = item['base_daily_demand']
            
            # Base expected mean demand for this store-item pair
            expected_mean = itm_base * s_mult * dow_multipliers[day_of_week] * annual_seasonality * trend
            
            # Occasional promotions (2% chance per day per store-item, 1.5x - 2.5x lift)
            promo_rand = np.random.uniform(0, 1, size=num_days)
            on_promo = (promo_rand < 0.025).astype(int)
            promo_lift = 1.0 + on_promo * np.random.uniform(0.4, 1.2, size=num_days)
            
            final_mean = expected_mean * promo_lift
            
            # Generate actual stochastic sales/demand using negative binomial or Poisson
            # Negative Binomial accounts for realistic retail overdispersion
            p_param = 0.65
            r_param = np.maximum(0.5, final_mean * (p_param / (1.0 - p_param)))
            sales = np.random.negative_binomial(r_param, p_param)
            
            # Ensure non-negative integers
            sales = np.maximum(0, sales)
            
            df_slice = pd.DataFrame({
                'date': dates,
                'store': s_id,
                'item': itm_id,
                'sales': sales,
                'on_promo': on_promo,
                'price': np.round(item['unit_price'] * np.where(on_promo == 1, 0.85, 1.0), 2)
            })
            records.append(df_slice)
            
    demand_df = pd.concat(records, ignore_index=True)
    demand_df['date'] = pd.to_datetime(demand_df['date'])
    
    return demand_df, items_df, store_df

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    print("Generating synthetic retail demand dataset (10 stores x 50 items x 5 years)...")
    demand_df, items_df, store_df = generate_retail_demand_data()
    
    demand_df.to_parquet("data/raw/sales_demand.parquet", index=False)
    items_df.to_csv("data/raw/items_metadata.csv", index=False)
    store_df.to_csv("data/raw/stores_metadata.csv", index=False)
    print(f"Data generation complete! Total demand records: {len(demand_df):,}")
    print(f"Date range: {demand_df['date'].min().date()} to {demand_df['date'].max().date()}")
