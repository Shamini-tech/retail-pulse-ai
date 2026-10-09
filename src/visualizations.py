import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

COLOR_PALETTE = {
    'primary': '#2563EB',     # Royal Blue
    'secondary': '#10B981',   # Emerald Green
    'warning': '#F59E0B',     # Amber
    'danger': '#EF4444',      # Coral Red
    'purple': '#8B5CF6',      # Violet
    'dark': '#1E293B',        # Slate 800
    'light': '#F8FAFC',       # Slate 50
    'gray': '#64748B'         # Slate 500
}

def plot_demand_actual_vs_pred(eval_df: pd.DataFrame, store_id: int, item_id: int) -> go.Figure:
    """
    Plots Actual Demand vs Model Forecasts (Naive, Holt-Winters, LightGBM) for a specific store-item.
    """
    subset = eval_df[(eval_df['store'] == store_id) & (eval_df['item'] == item_id)].sort_values('date')
    
    fig = go.Figure()
    
    # Actual Sales
    fig.add_trace(go.Scatter(
        x=subset['date'], y=subset['sales'],
        mode='lines+markers', name='Actual Demand',
        line=dict(color='#0F172A', width=2.5),
        marker=dict(size=4)
    ))
    
    # LightGBM Forecast
    if 'pred_lightgbm' in subset.columns:
        fig.add_trace(go.Scatter(
            x=subset['date'], y=subset['pred_lightgbm'],
            mode='lines', name='LightGBM Forecast (ML)',
            line=dict(color='#2563EB', width=2.5, dash='solid')
        ))
        
    # Holt-Winters Forecast
    if 'pred_holt_winters' in subset.columns:
        fig.add_trace(go.Scatter(
            x=subset['date'], y=subset['pred_holt_winters'],
            mode='lines', name='Holt-Winters Exp Smoothing',
            line=dict(color='#8B5CF6', width=1.8, dash='dot')
        ))
        
    # Historical DOW Mean Baseline
    if 'pred_naive_dow_mean' in subset.columns:
        fig.add_trace(go.Scatter(
            x=subset['date'], y=subset['pred_naive_dow_mean'],
            mode='lines', name='Naive Baseline (DOW Mean)',
            line=dict(color='#94A3B8', width=1.5, dash='dash')
        ))
        
    fig.update_layout(
        title=f"<b>Demand Forecast Comparison</b> | Store {store_id} - Item {item_id}",
        xaxis_title="Date",
        yaxis_title="Daily Units Sold",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_abc_xyz_matrix(matrix_df: pd.DataFrame) -> go.Figure:
    """
    Generates interactive 9-box ABC-XYZ segmentation scatter & heat matrix.
    """
    fig = px.scatter(
        matrix_df,
        x='cv',
        y='total_revenue',
        color='segment',
        size='total_units_sold',
        hover_name='item_name',
        hover_data=['category', 'unit_price', 'abc_class', 'xyz_class', 'cum_revenue_share'],
        log_y=True,
        color_discrete_map={
            'AX': '#059669', 'AY': '#10B981', 'AZ': '#34D399',
            'BX': '#2563EB', 'BY': '#60A5FA', 'BZ': '#93C5FD',
            'CX': '#D97706', 'CY': '#FBBF24', 'CZ': '#FCA5A5'
        },
        labels={
            'cv': 'Demand Volatility (Coefficient of Variation)',
            'total_revenue': 'Total Revenue ($ Log Scale)',
            'segment': 'ABC-XYZ Segment'
        },
        title="<b>ABC-XYZ Inventory Portfolio Matrix</b> (Size = Total Units Sold)"
    )
    
    # Add vertical XYZ boundary lines
    fig.add_vline(x=0.5, line_dash="dash", line_color="#94A3B8", annotation_text="X | Y Cutoff (CV=0.5)")
    fig.add_vline(x=0.9, line_dash="dash", line_color="#94A3B8", annotation_text="Y | Z Cutoff (CV=0.9)")
    
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_cost_breakdown_comparison(comp_metrics_df: pd.DataFrame) -> go.Figure:
    """
    Plots stacked horizontal bar chart comparing cost breakdown (Holding, Ordering, Stockout Penalty) between policies.
    """
    categories = comp_metrics_df['Policy'].tolist()
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=categories,
        x=comp_metrics_df['Holding Cost ($)'],
        name='Holding Cost ($)',
        orientation='h',
        marker=dict(color='#3B82F6')
    ))
    
    fig.add_trace(go.Bar(
        y=categories,
        x=comp_metrics_df['Ordering Cost ($)'],
        name='Ordering Cost ($)',
        orientation='h',
        marker=dict(color='#F59E0B')
    ))
    
    fig.add_trace(go.Bar(
        y=categories,
        x=comp_metrics_df['Stockout Penalty ($)'],
        name='Stockout Penalty ($)',
        orientation='h',
        marker=dict(color='#EF4444')
    ))
    
    fig.update_layout(
        barmode='stack',
        title="<b>Operating Cost Breakdown: Naive vs Optimized Policy</b>",
        xaxis_title="Cost ($ USD)",
        yaxis_title="Policy",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_daily_inventory_trajectory(daily_naive: pd.DataFrame, daily_opt: pd.DataFrame) -> go.Figure:
    """
    Plots daily aggregate on-hand inventory and stockout events over the 90-day holdout.
    """
    fig = go.Figure()
    
    # Naive On-hand
    fig.add_trace(go.Scatter(
        x=daily_naive['date'], y=daily_naive['on_hand'],
        mode='lines', name='Naive Policy: On-Hand Stock',
        line=dict(color='#94A3B8', width=2, dash='dash')
    ))
    
    # Optimized On-hand
    fig.add_trace(go.Scatter(
        x=daily_opt['date'], y=daily_opt['on_hand'],
        mode='lines', name='Optimized Policy: On-Hand Stock',
        line=dict(color='#10B981', width=2.5)
    ))
    
    # Naive Stockouts
    fig.add_trace(go.Bar(
        x=daily_naive['date'], y=daily_naive['stockouts'],
        name='Naive Stockout Units',
        marker=dict(color='rgba(239, 68, 68, 0.4)')
    ))
    
    # Optimized Stockouts
    fig.add_trace(go.Bar(
        x=daily_opt['date'], y=daily_opt['stockouts'],
        name='Optimized Stockout Units',
        marker=dict(color='rgba(16, 185, 129, 0.6)')
    ))
    
    fig.update_layout(
        title="<b>Daily Aggregate Inventory & Stockouts Over 90-Day Simulation</b>",
        xaxis_title="Date",
        yaxis_title="Units",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_service_level_frontier(frontier_df: pd.DataFrame) -> go.Figure:
    """
    Plots Total Operating Cost vs Target Service Level curve showing the cost-optimal minimum.
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=frontier_df['Target Service Level (%)'],
        y=frontier_df['Total Cost ($)'],
        mode='lines+markers',
        name='Total Operational Cost ($)',
        line=dict(color='#1E293B', width=3),
        marker=dict(size=8, color='#2563EB')
    ))
    
    fig.add_trace(go.Scatter(
        x=frontier_df['Target Service Level (%)'],
        y=frontier_df['Holding Cost ($)'],
        mode='lines',
        name='Holding Cost ($)',
        line=dict(color='#3B82F6', dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=frontier_df['Target Service Level (%)'],
        y=frontier_df['Stockout Cost ($)'],
        mode='lines',
        name='Stockout Penalty ($)',
        line=dict(color='#EF4444', dash='dash')
    ))
    
    # Find minimum cost service level
    min_cost_idx = frontier_df['Total Cost ($)'].idxmin()
    min_row = frontier_df.iloc[min_cost_idx]
    
    fig.add_annotation(
        x=min_row['Target Service Level (%)'],
        y=min_row['Total Cost ($)'],
        text=f"Cost-Optimal SL: {min_row['Target Service Level (%)']}% (${min_row['Total Cost ($)']:,.0f})",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#10B981",
        arrowsize=1.2,
        bgcolor="#ECFDF5",
        bordercolor="#10B981",
        borderwidth=1.5
    )
    
    fig.update_layout(
        title="<b>Service Level vs Inventory Cost Trade-Off Frontier</b>",
        xaxis_title="Target Cycle Service Level (%)",
        yaxis_title="Cost ($ USD)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig
