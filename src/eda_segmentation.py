import pandas as pd
import numpy as np

def perform_abc_analysis(demand_df: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs ABC Segmentation based on revenue contribution.
    - Class A: Top 80% of cumulative revenue (High value, tight control)
    - Class B: Next 15% of cumulative revenue (Medium value, moderate control)
    - Class C: Bottom 5% of cumulative revenue (Low value, simple control)
    """
    # Merge sales with item unit price to get revenue
    merged = demand_df.merge(items_df[['item_id', 'unit_price', 'category', 'item_name']], 
                             left_on='item', right_on='item_id', how='left')
    
    # Calculate total revenue and total volume per item
    item_summary = merged.groupby('item').agg(
        total_units_sold=('sales', 'sum'),
        total_revenue=('sales', lambda s: (s * merged.loc[s.index, 'price']).sum()),
        unit_price=('unit_price', 'first'),
        category=('category', 'first'),
        item_name=('item_name', 'first')
    ).reset_index()
    
    # Sort items by revenue descending
    item_summary = item_summary.sort_values(by='total_revenue', ascending=False).reset_index(drop=True)
    
    # Calculate cumulative revenue percentage
    total_rev = item_summary['total_revenue'].sum()
    item_summary['revenue_share'] = (item_summary['total_revenue'] / total_rev) * 100
    item_summary['cum_revenue_share'] = item_summary['revenue_share'].cumsum()
    
    # Assign ABC Class
    def assign_abc(cum_pct):
        if cum_pct <= 80.0:
            return 'A'
        elif cum_pct <= 95.0:
            return 'B'
        else:
            return 'C'
            
    # For borderline case where first item exceeds 80%
    item_summary['abc_class'] = item_summary['cum_revenue_share'].apply(assign_abc)
    # Ensure top item is at least 'A'
    if len(item_summary) > 0 and item_summary.loc[0, 'abc_class'] != 'A':
        item_summary.loc[0, 'abc_class'] = 'A'
        
    return item_summary

def perform_xyz_analysis(demand_df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs XYZ Segmentation based on demand predictability (Coefficient of Variation: CV = std / mean).
    - Class X: CV <= 0.5 (Very steady, predictable demand, low safety stock required)
    - Class Y: 0.5 < CV <= 1.0 (Moderate variation, seasonal/promotional fluctuations)
    - Class Z: CV > 1.0 (Highly sporadic or volatile demand, higher safety buffer needed)
    """
    # Group by item and date (total daily demand across all stores)
    daily_item_demand = demand_df.groupby(['item', 'date'])['sales'].sum().reset_index()
    
    stats = daily_item_demand.groupby('item')['sales'].agg(
        mean_daily_demand='mean',
        std_daily_demand='std'
    ).reset_index()
    
    stats['cv'] = stats['std_daily_demand'] / (stats['mean_daily_demand'] + 1e-6)
    
    def assign_xyz(cv):
        if cv <= 0.5:
            return 'X'
        elif cv <= 0.9:
            return 'Y'
        else:
            return 'Z'
            
    stats['xyz_class'] = stats['cv'].apply(assign_xyz)
    return stats

def get_combined_abc_xyz_matrix(demand_df: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines ABC and XYZ segmentation into a 9-box inventory matrix:
    - AX, AY, AZ, BX, BY, BZ, CX, CY, CZ
    """
    abc_df = perform_abc_analysis(demand_df, items_df)
    xyz_df = perform_xyz_analysis(demand_df)
    
    matrix_df = abc_df.merge(xyz_df, on='item', how='inner')
    matrix_df['segment'] = matrix_df['abc_class'] + matrix_df['xyz_class']
    
    # Add strategic management guidance per segment
    guidance_map = {
        'AX': 'High Value, High Predictability: JIT reordering, lean safety stock, automated replenishment',
        'AY': 'High Value, Medium Predictability: Advanced ML forecasting, frequent reviews, dynamic safety stock',
        'AZ': 'High Value, High Volatility: Close human supervision, flexible supplier agreements, make-to-order where possible',
        'BX': 'Medium Value, High Predictability: Periodic review, standard safety buffer, batch EOQ replenishment',
        'BY': 'Medium Value, Medium Predictability: Statistical/ML forecasting, moderate buffer stock',
        'BZ': 'Medium Value, High Volatility: Buffer stock or consignment inventory, seasonal stocking',
        'CX': 'Low Value, High Predictability: High order quantities (large EOQ), automated bulk reorders, minimal attention',
        'CY': 'Low Value, Medium Predictability: Simple rule-of-thumb min-max stock, low management effort',
        'CZ': 'Low Value, High Volatility: Keep minimal stock, drop-ship or reorder only upon demand spikes'
    }
    matrix_df['strategy'] = matrix_df['segment'].map(guidance_map)
    return matrix_df

if __name__ == "__main__":
    demand_df = pd.read_parquet("data/raw/sales_demand.parquet")
    items_df = pd.read_csv("data/raw/items_metadata.csv")
    
    matrix = get_combined_abc_xyz_matrix(demand_df, items_df)
    print("ABC-XYZ Segmentation Distribution:")
    print(matrix['segment'].value_counts())
