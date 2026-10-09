import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Page Configuration
st.set_page_config(
    page_title="Retail Demand Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for modern, premium appearance
st.markdown("""
<style>
    /* Main container and typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Metric Card Styling */
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border-radius: 12px;
        padding: 20px;
        color: #FFFFFF;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        border: 1px solid #334155;
        margin-bottom: 12px;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 6px 0;
        color: #F8FAFC;
    }
    .metric-delta-positive {
        color: #10B981;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .metric-delta-negative {
        color: #EF4444;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    /* Highlight Cards */
    .highlight-box {
        background-color: #F0FDF4;
        border-left: 5px solid #10B981;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 20px;
    }
    .highlight-box-blue {
        background-color: #EFF6FF;
        border-left: 5px solid #3B82F6;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 20px;
    }
    
    /* Strategy Badge */
    .strategy-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    /* Dataframe table polish */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions for data loading & caching
@st.cache_data
def load_all_data():
    # If data does not exist, run pipeline once
    if not os.path.exists("data/processed/forecast_eval_90d.parquet"):
        from main import run_end_to_end_pipeline
        run_end_to_end_pipeline()
        
    demand_df = pd.read_parquet("data/raw/sales_demand.parquet")
    items_df = pd.read_csv("data/raw/items_metadata.csv")
    stores_df = pd.read_csv("data/raw/stores_metadata.csv")
    eval_df = pd.read_parquet("data/processed/forecast_eval_90d.parquet")
    metrics_df = pd.read_csv("data/processed/forecast_metrics_summary.csv")
    feat_imp_df = pd.read_csv("data/processed/feature_importances.csv")
    segment_df = pd.read_csv("data/processed/abc_xyz_segmentation.csv")
    policy_df = pd.read_csv("data/processed/inventory_policy_95pct.csv")
    comp_df = pd.read_csv("data/processed/policy_comparison_summary.csv")
    sim_detailed_df = pd.read_parquet("data/processed/simulation_results_detailed.parquet")
    frontier_df = pd.read_csv("data/processed/service_level_frontier.csv")
    
    return {
        'demand': demand_df,
        'items': items_df,
        'stores': stores_df,
        'eval': eval_df,
        'metrics': metrics_df,
        'feat_imp': feat_imp_df,
        'segment': segment_df,
        'policy': policy_df,
        'comp': comp_df,
        'sim_detailed': sim_detailed_df,
        'frontier': frontier_df
    }

try:
    data = load_all_data()
except Exception as e:
    st.error(f"Error loading processed dataset: {e}. Please ensure data files are generated.")
    st.stop()

# SIDEBAR CONTROLS
st.sidebar.image("https://img.icons8.com/fluency/96/shop.png", width=60)
st.sidebar.title("Retail Intelligence")
st.sidebar.caption("Demand Forecasting & Inventory Optimization")

menu_choice = st.sidebar.radio(
    "Navigation Modules",
    [
        "📊 Executive KPI Dashboard",
        "🔍 ABC-XYZ Segmentation Matrix",
        "📈 Demand Forecasting Hub",
        "📦 Inventory Policy Optimizer",
        "🎲 90-Day Simulation & Comparison",
        "📉 Service Level Cost Frontier",
        "📑 Assumptions & Managerial Takeaways"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Global Parameters")
target_sl = st.sidebar.slider("Target Service Level (%)", min_value=80.0, max_value=99.5, value=95.0, step=0.5)
selected_store = st.sidebar.selectbox("Filter Store", options=sorted(data['stores']['store_id'].unique()), format_func=lambda s: f"Store {s:02d}")
selected_item = st.sidebar.selectbox("Filter Item", options=sorted(data['items']['item_id'].unique()), format_func=lambda i: f"Item {i:02d} ({data['items'].loc[data['items']['item_id']==i, 'category'].values[0]})")

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tech Stack**: LightGBM, Statsmodels, SciPy, Pandas, Plotly, Streamlit")

# ==========================================
# 1. EXECUTIVE KPI DASHBOARD
# ==========================================
if menu_choice == "📊 Executive KPI Dashboard":
    st.title("📊 Executive Summary & Performance KPIs")
    st.markdown("Overview of demand forecasting accuracy, operational inventory costs, stockout reduction, and bottom-line dollar savings.")
    
    # Financial metrics calculations
    naive_cost = data['comp'].loc[0, 'Total Cost ($)']
    opt_cost = data['comp'].loc[1, 'Total Cost ($)']
    savings_val = naive_cost - opt_cost
    savings_pct = (savings_val / naive_cost) * 100.0
    
    naive_stockouts = data['comp'].loc[0, 'Total Stockout Units']
    opt_stockouts = data['comp'].loc[1, 'Total Stockout Units']
    stockout_reduction_pct = ((naive_stockouts - opt_stockouts) / (naive_stockouts + 1e-6)) * 100.0
    
    best_wape = data['metrics'].loc[0, 'WAPE (%)']
    best_model = data['metrics'].loc[0, 'Model']
    
    # Top KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Operating Cost Savings</div>
            <div class="metric-value">${savings_val:,.0f}</div>
            <div class="metric-delta-positive">↓ {savings_pct:.1f}% Cost Reduction</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Best Forecast Accuracy</div>
            <div class="metric-value">{best_wape:.1f}% WAPE</div>
            <div class="metric-delta-positive">🏆 {best_model}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Stockout Elimination</div>
            <div class="metric-value">{stockout_reduction_pct:.1f}%</div>
            <div class="metric-delta-positive">Lost units: {naive_stockouts:,} → {opt_stockouts:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Optimized Fill Rate</div>
            <div class="metric-value">{data['comp'].loc[1, 'Fill Rate (%)']:.2f}%</div>
            <div class="metric-delta-positive">Target SL: {target_sl}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Executive Highlights
    st.markdown(f"""
    <div class="highlight-box">
        <strong>Executive Takeaway:</strong> Transitioning from rule-of-thumb restocking to a <strong>LightGBM Forecast-Driven ROP + EOQ Inventory Policy</strong> unlocks <strong>${savings_val:,.2f} in 90-day operational savings ({savings_pct:.1f}%)</strong> across 10 stores while simultaneously boosting order fill rate to <strong>{data['comp'].loc[1, 'Fill Rate (%)']:.2f}%</strong>.
    </div>
    """, unsafe_allow_html=True)
    
    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("💰 Policy Cost Breakdown Comparison")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            name='Holding Cost', y=data['comp']['Policy'], x=data['comp']['Holding Cost ($)'],
            orientation='h', marker_color='#3B82F6'
        ))
        fig_bar.add_trace(go.Bar(
            name='Ordering Cost', y=data['comp']['Policy'], x=data['comp']['Ordering Cost ($)'],
            orientation='h', marker_color='#F59E0B'
        ))
        fig_bar.add_trace(go.Bar(
            name='Stockout Penalty', y=data['comp']['Policy'], x=data['comp']['Stockout Penalty ($)'],
            orientation='h', marker_color='#EF4444'
        ))
        fig_bar.update_layout(
            barmode='stack', template="plotly_white", height=320,
            xaxis_title="Cost ($ USD)", margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with col_right:
        st.subheader("🏷️ Portfolio Revenue Share by ABC Class")
        abc_agg = data['segment'].groupby('abc_class')['total_revenue'].sum().reset_index()
        fig_pie = px.pie(
            abc_agg, values='total_revenue', names='abc_class',
            color='abc_class',
            color_discrete_map={'A': '#10B981', 'B': '#3B82F6', 'C': '#F59E0B'},
            hole=0.45
        )
        fig_pie.update_layout(template="plotly_white", height=320, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

# ==========================================
# 2. ABC-XYZ SEGMENTATION MATRIX
# ==========================================
elif menu_choice == "🔍 ABC-XYZ Segmentation Matrix":
    st.title("🔍 ABC-XYZ Inventory Segmentation Portfolio")
    st.markdown("Strategic multi-criteria classification: **ABC** by Revenue Contribution (Pareto 80/15/5) & **XYZ** by Demand Volatility ($CV = \sigma / \mu$).")
    
    col_mat, col_stat = st.columns([1.5, 1])
    
    with col_mat:
        fig_matrix = px.scatter(
            data['segment'],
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
                'total_revenue': '5-Year Cumulative Revenue ($ Log Scale)',
                'segment': 'Segment'
            },
            title="<b>9-Box Portfolio Matrix (Bubble Size = Units Sold)</b>"
        )
        fig_matrix.add_vline(x=0.5, line_dash="dash", line_color="#94A3B8", annotation_text="X | Y Cutoff")
        fig_matrix.add_vline(x=0.9, line_dash="dash", line_color="#94A3B8", annotation_text="Y | Z Cutoff")
        fig_matrix.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_matrix, use_container_width=True)
        
    with col_stat:
        st.subheader("📦 SKU Distribution per Segment")
        seg_counts = data['segment']['segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'SKU Count']
        st.dataframe(seg_counts, use_container_width=True, hide_index=True)
        
        st.subheader("🎯 Inventory Control Strategies")
        st.markdown("""
        - **AX/AY**: High value, steady demand. Utilize automated JIT replenishment with tight dynamic safety stock.
        - **AZ**: High value, volatile demand. Close managerial supervision, supplier consignment agreements.
        - **BX/BY**: Medium value. Standard EOQ batch replenishments with periodic reviews.
        - **CX/CY**: Low value. Bulk ordering with high EOQ to minimize ordering overhead.
        """)
        
    st.subheader("📋 Item-Level ABC-XYZ Master Data")
    st.dataframe(
        data['segment'][['item', 'item_name', 'category', 'unit_price', 'total_revenue', 'cum_revenue_share', 'cv', 'segment', 'strategy']],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 3. DEMAND FORECASTING HUB
# ==========================================
elif menu_choice == "📈 Demand Forecasting Hub":
    st.title("📈 Demand Forecasting Engine & Model Benchmarks")
    st.markdown("Comparison of baseline heuristics, statistical time-series models, and Gradient Boosted ML (LightGBM) on the 90-day holdout dataset.")
    
    # Metrics Table
    st.subheader("🏆 Model Performance Leaderboard (90-Day Holdout)")
    st.dataframe(
        data['metrics'].style.highlight_min(subset=['WAPE (%)', 'MAE', 'RMSE', 'MAPE (%)'], color='#DCFCE7'),
        use_container_width=True,
        hide_index=True
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Store-Item Time Series Forecast Chart
    st.subheader(f"📊 Demand Forecast vs Actuals: Store {selected_store} | Item {selected_item}")
    
    eval_sub = data['eval'][(data['eval']['store'] == selected_store) & (data['eval']['item'] == selected_item)].sort_values('date')
    
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=eval_sub['date'], y=eval_sub['sales'],
        mode='lines+markers', name='Actual Demand',
        line=dict(color='#0F172A', width=2.5), marker=dict(size=4)
    ))
    fig_ts.add_trace(go.Scatter(
        x=eval_sub['date'], y=eval_sub['pred_lightgbm'],
        mode='lines', name='LightGBM Forecast (ML)',
        line=dict(color='#2563EB', width=2.5)
    ))
    if 'pred_holt_winters' in eval_sub.columns:
        fig_ts.add_trace(go.Scatter(
            x=eval_sub['date'], y=eval_sub['pred_holt_winters'],
            mode='lines', name='Holt-Winters Exp Smoothing',
            line=dict(color='#8B5CF6', width=1.8, dash='dot')
        ))
    if 'pred_naive_dow_mean' in eval_sub.columns:
        fig_ts.add_trace(go.Scatter(
            x=eval_sub['date'], y=eval_sub['pred_naive_dow_mean'],
            mode='lines', name='Historical DOW Mean Baseline',
            line=dict(color='#94A3B8', width=1.5, dash='dash')
        ))
        
    fig_ts.update_layout(
        template="plotly_white", height=420,
        xaxis_title="Date", yaxis_title="Units Sold",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_ts, use_container_width=True)
    
    # Feature Importances & Residual Diagnostics
    col_feat, col_res = st.columns(2)
    with col_feat:
        st.subheader("🌲 LightGBM Top Feature Importances")
        top_feat = data['feat_imp'].head(12)
        fig_feat = px.bar(
            top_feat, x='importance', y='feature',
            orientation='h', color='importance',
            color_continuous_scale='Blues'
        )
        fig_feat.update_layout(
            yaxis=dict(autorange="reversed"), template="plotly_white",
            height=360, margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_feat, use_container_width=True)
        
    with col_res:
        st.subheader("🎯 Forecast Error Distribution")
        eval_sub['residual'] = eval_sub['sales'] - eval_sub['pred_lightgbm']
        fig_hist = px.histogram(
            eval_sub, x='residual', nbins=25,
            color_discrete_sequence=['#2563EB'],
            marginal="box"
        )
        fig_hist.update_layout(
            template="plotly_white", height=360,
            xaxis_title="Prediction Residual (Actual - Forecast)",
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ==========================================
# 4. INVENTORY POLICY OPTIMIZER
# ==========================================
elif menu_choice == "📦 Inventory Policy Optimizer":
    st.title("📦 Inventory Policy Optimization Calculator")
    st.markdown("Translates demand forecasts and uncertainty into actionable inventory replenishment decisions (**Safety Stock**, **Reorder Point**, **EOQ**).")
    
    # Formula explanation cards
    st.markdown("""
    <div class="highlight-box-blue">
        <h4>📐 Core Optimization Mathematics</h4>
        <ul>
            <li><strong>Safety Stock (SS):</strong> <code>SS = Z(SL) × RMSE × √LeadTime</code> (Protects against forecast error during lead time)</li>
            <li><strong>Reorder Point (ROP):</strong> <code>ROP = (Mean Daily Demand × Lead Time) + Safety Stock</code></li>
            <li><strong>Economic Order Quantity (EOQ):</strong> <code>EOQ = √[(2 × Annual Demand × Ordering Cost) / Annual Holding Cost]</code></li>
            <li><strong>Max Inventory Level:</strong> <code>Max Stock = ROP + EOQ</code></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Store-Item Policy Inspector
    item_meta = data['items'][data['items']['item_id'] == selected_item].iloc[0]
    sub_eval = data['eval'][(data['eval']['store'] == selected_store) & (data['eval']['item'] == selected_item)]
    
    daily_mean = sub_eval['sales'].mean()
    rmse_val = np.sqrt(np.mean((sub_eval['sales'] - sub_eval['pred_lightgbm']) ** 2))
    lead_time = int(item_meta['lead_time_days'])
    order_cost = float(item_meta['order_cost'])
    daily_h = float(item_meta['daily_holding_cost'])
    
    # Calculate SS, ROP, EOQ dynamically based on slider target_sl
    from src.inventory_policy import calculate_safety_stock, calculate_reorder_point, calculate_eoq, get_z_score
    z_val = get_z_score(target_sl)
    ss_calc = calculate_safety_stock(rmse_val, lead_time, service_level_pct=target_sl)
    rop_calc = calculate_reorder_point(daily_mean, lead_time, ss_calc)
    eoq_calc = calculate_eoq(daily_mean * 365.0, order_cost, daily_h * 365.0)
    
    st.subheader(f"🔍 Replenishment Parameters: Store {selected_store:02d} | Item {selected_item:02d} ({item_meta['item_name']})")
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    with pcol1:
        st.metric("Lead Time Demand", f"{daily_mean * lead_time:.1f} units", f"LT = {lead_time} days")
    with pcol2:
        st.metric(f"Safety Stock ({target_sl}% SL)", f"{int(np.ceil(ss_calc))} units", f"Z = {z_val:.2f}")
    with pcol3:
        st.metric("Reorder Point (ROP)", f"{int(np.ceil(rop_calc))} units", "Trigger threshold")
    with pcol4:
        st.metric("Optimal Batch (EOQ)", f"{int(np.ceil(eoq_calc))} units", f"${order_cost:.0f} setup cost")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.subheader("📋 Master Inventory Policy Table (All 500 Store-Item Pairs)")
    st.dataframe(
        data['policy'][['store', 'item', 'item_name', 'category', 'lead_time_days', 'lead_time_demand', 'safety_stock', 'reorder_point', 'eoq', 'max_inventory']],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 5. 90-DAY SIMULATION & COMPARISON
# ==========================================
elif menu_choice == "🎲 90-Day Simulation & Comparison":
    st.title("🎲 90-Day Discrete-Event Inventory Simulation")
    st.markdown("Validates policy performance day-by-day under real customer demand arrivals, replenishment lead times, and financial cost accounting.")
    
    # Comparison Summary Card
    st.subheader("📊 Policy Comparison Summary (90-Day Holdout)")
    st.dataframe(data['comp'], use_container_width=True, hide_index=True)
    
    # Financial metrics calculations
    naive_c = data['comp'].loc[0, 'Total Cost ($)']
    opt_c = data['comp'].loc[1, 'Total Cost ($)']
    savings = naive_c - opt_c
    pct_save = (savings / naive_c) * 100.0
    
    st.markdown(f"""
    <div class="highlight-box">
        🎉 <strong>Optimization Advantage:</strong> The Forecast-Driven Optimized Policy achieves <strong>${savings:,.2f} lower operating cost ({pct_save:.1f}% savings)</strong> and slashes stockout incidents by <strong>{data['comp'].loc[0, 'Total Stockout Units'] - data['comp'].loc[1, 'Total Stockout Units']:,} units</strong>.
    </div>
    """, unsafe_allow_html=True)
    
    # Aggregate On-Hand & Stockouts Trajectory
    st.subheader("📈 Daily Inventory Position & Stockout Trajectory")
    dates = sorted(data['eval']['date'].unique())
    
    # Aggregate daily stats across all pairs from detailed simulation dataframe
    sub_sim_naive = data['sim_detailed'][data['sim_detailed']['policy'] == 'Naive Baseline']
    sub_sim_opt = data['sim_detailed'][data['sim_detailed']['policy'].str.contains('Optimized')]
    
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        st.subheader("📦 Fill Rate Comparison")
        fig_fr = go.Figure(go.Bar(
            x=data['comp']['Policy'], y=data['comp']['Fill Rate (%)'],
            text=data['comp']['Fill Rate (%)'].apply(lambda x: f"{x:.2f}%"),
            textposition='auto',
            marker_color=['#94A3B8', '#10B981']
        ))
        fig_fr.update_layout(template="plotly_white", yaxis_range=[85, 100], height=320)
        st.plotly_chart(fig_fr, use_container_width=True)
        
    with sim_col2:
        st.subheader("🚫 Total Stockout Units Comparison")
        fig_so = go.Figure(go.Bar(
            x=data['comp']['Policy'], y=data['comp']['Total Stockout Units'],
            text=data['comp']['Total Stockout Units'].apply(lambda x: f"{x:,}"),
            textposition='auto',
            marker_color=['#EF4444', '#10B981']
        ))
        fig_so.update_layout(template="plotly_white", height=320)
        st.plotly_chart(fig_so, use_container_width=True)
        
    st.subheader("🔍 Store-Item Detailed Simulation Breakdown")
    st.dataframe(
        data['sim_detailed'][['store', 'item', 'policy', 'rop', 'order_qty', 'total_cost', 'holding_cost', 'ordering_cost', 'stockout_cost', 'fill_rate_pct', 'stockout_days']],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 6. SERVICE LEVEL COST FRONTIER
# ==========================================
elif menu_choice == "📉 Service Level Cost Frontier":
    st.title("📉 Service Level Cost Optimization Frontier")
    st.markdown("Evaluates the fundamental trade-off: **Holding Costs** (which increase with higher service levels) vs **Stockout Penalties** (which drop with higher service levels).")
    
    min_idx = data['frontier']['Total Cost ($)'].idxmin()
    best_row = data['frontier'].iloc[min_idx]
    
    fig_front = go.Figure()
    fig_front.add_trace(go.Scatter(
        x=data['frontier']['Target Service Level (%)'],
        y=data['frontier']['Total Cost ($)'],
        mode='lines+markers', name='Total Operational Cost ($)',
        line=dict(color='#1E293B', width=3.5), marker=dict(size=8, color='#2563EB')
    ))
    fig_front.add_trace(go.Scatter(
        x=data['frontier']['Target Service Level (%)'],
        y=data['frontier']['Holding Cost ($)'],
        mode='lines', name='Holding Cost ($)',
        line=dict(color='#3B82F6', dash='dash')
    ))
    fig_front.add_trace(go.Scatter(
        x=data['frontier']['Target Service Level (%)'],
        y=data['frontier']['Stockout Cost ($)'],
        mode='lines', name='Stockout Penalty ($)',
        line=dict(color='#EF4444', dash='dash')
    ))
    
    fig_front.add_annotation(
        x=best_row['Target Service Level (%)'],
        y=best_row['Total Cost ($)'],
        text=f"Optimal SL: {best_row['Target Service Level (%)']}% (${best_row['Total Cost ($)']:,.0f})",
        showarrow=True, arrowhead=2, arrowcolor="#10B981", arrowsize=1.3,
        bgcolor="#ECFDF5", bordercolor="#10B981", borderwidth=1.5
    )
    fig_front.update_layout(
        template="plotly_white", height=450,
        xaxis_title="Target Cycle Service Level (%)",
        yaxis_title="Total Cost ($ USD)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_front, use_container_width=True)
    
    st.subheader("📊 Frontier Sensitivity Table")
    st.dataframe(data['frontier'], use_container_width=True, hide_index=True)

# ==========================================
# 7. ASSUMPTIONS & MANAGERIAL TAKEAWAYS
# ==========================================
elif menu_choice == "📑 Assumptions & Managerial Takeaways":
    st.title("📑 Assumptions, Limitations & Strategic Recommendations")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📋 Documented Model Assumptions")
        st.markdown("""
        1. **Demand Distribution**: Stochastic customer demand modeled with negative binomial overdispersion and realistic holiday/day-of-week seasonality.
        2. **Replenishment Lead Time**: Deterministic supplier lead time per SKU (2 to 14 days) based on supplier SLAs.
        3. **Inventory Review Policy**: Continuous review $(s, Q)$ policy where orders are triggered immediately upon inventory position dropping to or below $ROP$.
        4. **Cost Parameters**:
           - Fixed ordering cost $S \in [\$30, \$150]$ per replenishment order.
           - Holding cost rate $H = 25\%$ of unit cost per annum.
           - Stockout penalty $p = 1.5 \times$ Gross Unit Margin (accounts for lost margin and customer churn).
        5. **Unmet Demand**: Treated as lost sales (unfulfilled demand is not backordered).
        """)
        
    with col_b:
        st.subheader("⚠️ Limitations & Risk Considerations")
        st.markdown("""
        1. **Supply Chain Bottlenecks**: Real-world supplier lead times can vary due to port delays or vendor stockouts. Lead time variance should be integrated into safety stock for critical SKUs.
        2. **Multi-Echelon Interactions**: Store replenishments rely on a central distribution center (DC). Coordinated multi-echelon replenishment can further minimize safety stocks.
        3. **Perishability & Expiration**: Perishable SKUs (Dairy, Produce) require FIFO tracking and shelf-life constraints in the objective function.
        4. **Truckload & Minimum Order Quantities (MOQ)**: Real supplier contracts often enforce MOQs or full pallet/truckload batching constraints.
        """)
        
    st.markdown("---")
    st.subheader("💡 Strategic Recommendations for Retail Operations")
    st.markdown("""
    - **Automate AX/AY SKUs**: Fast-moving, predictable items should be fully automated with daily forecast-driven ROP reorders to minimize stockout risks.
    - **Differentiate Service Levels by Segment**: Do not apply a blanket 95% service level across all items. High-margin Class A SKUs should target 98%+, while Class C items can operate at 90-92% to free up working capital.
    - **Dynamic vs Static Buffer Updates**: Update ROP and EOQ dynamically before promotional events and holiday peaks rather than keeping fixed quarterly parameters.
    """)

st.markdown("---")
st.caption("Retail Demand Forecasting and Inventory Optimization System | Built with Streamlit, LightGBM, and Plotly.")
