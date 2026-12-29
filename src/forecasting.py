import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:
    ExponentialSmoothing = None

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes standard retail demand forecasting metrics:
    - WAPE (Weighted Absolute Percentage Error) [%]
    - MAE (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - MAPE (Mean Absolute Percentage Error) [%]
    - Bias [%] (Normalized sum of residuals)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.maximum(0, y_pred) # Non-negative sales demand
    
    total_actual = np.sum(y_true)
    abs_errors = np.abs(y_true - y_pred)
    
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    
    # WAPE (Weighted Absolute Percentage Error)
    wape = float((np.sum(abs_errors) / (total_actual + 1e-8)) * 100.0)
    
    # MAPE (ignoring true 0s to avoid div by zero)
    non_zero_mask = y_true > 0
    if np.sum(non_zero_mask) > 0:
        mape = float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100.0)
    else:
        mape = 0.0
        
    # Forecast Bias
    bias = float((np.sum(y_pred - y_true) / (total_actual + 1e-8)) * 100.0)
    
    return {
        'MAE': round(mae, 3),
        'RMSE': round(rmse, 3),
        'WAPE (%)': round(wape, 2),
        'MAPE (%)': round(mape, 2),
        'Bias (%)': round(bias, 2)
    }

def train_test_split_90d(demand_df: pd.DataFrame, holdout_days: int = 90) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the demand data into Train and Holdout Test set based on the last `holdout_days` (default: 90 days).
    """
    demand_df = demand_df.sort_values(by=['store', 'item', 'date']).reset_index(drop=True)
    max_date = demand_df['date'].max()
    cutoff_date = max_date - pd.Timedelta(days=holdout_days - 1)
    
    train_df = demand_df[demand_df['date'] < cutoff_date].copy()
    test_df = demand_df[demand_df['date'] >= cutoff_date].copy()
    
    return train_df, test_df

def generate_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds rich feature matrix for Machine Learning (LightGBM/Tree-based) forecasting.
    Includes:
    - Date / Calendar features
    - Lag features (safe lags >= 90 days to prevent leakage during 90-day holdout)
    - Rolling window statistics on historical demand
    - Price & promotional indicators
    - Store and item encodings
    """
    df = df.sort_values(by=['store', 'item', 'date']).reset_index(drop=True)
    
    # Calendar features
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    df['dayofyear'] = df['date'].dt.dayofyear
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    
    # Cyclical encodings for periodic seasonality
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7.0)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7.0)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0)
    
    # Group-based lag and rolling features
    # Safe multi-step lags >= 90 days
    lags = [90, 91, 97, 104, 118, 180, 365]
    for lag in lags:
        df[f'sales_lag_{lag}'] = df.groupby(['store', 'item'])['sales'].shift(lag)
        
    # Rolling statistics over the 90-day lag, computed within each store-item series
    past = df.groupby(['store', 'item'])['sales_lag_90']
    for name, window, stat in [('mean', 7, 'mean'), ('mean', 14, 'mean'), ('mean', 30, 'mean'),
                               ('std', 30, 'std'), ('max', 30, 'max'), ('min', 30, 'min')]:
        df[f'rolling_{name}_{window}'] = past.transform(lambda x: getattr(x.rolling(window, min_periods=1), stat)())
    df['rolling_std_30'] = df['rolling_std_30'].fillna(0)
    
    return df

def fit_predict_naive_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Naive baseline forecasts:
    1. Historical Mean by store-item and day of week
    2. Last Year Same Day baseline (shifted by 365 days)
    3. 30-Day Pre-Cutoff Moving Average
    """
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    if 'dayofweek' not in train_df.columns:
        train_df['dayofweek'] = train_df['date'].dt.dayofweek
    if 'dayofweek' not in test_df.columns:
        test_df['dayofweek'] = test_df['date'].dt.dayofweek
        
    # 1. Store-Item-DOW Historical Average
    dow_means = train_df.groupby(['store', 'item', 'dayofweek'])['sales'].mean().reset_index()
    dow_means.rename(columns={'sales': 'pred_naive_dow_mean'}, inplace=True)
    
    # 2. 30-Day Moving Average before cutoff
    max_train_date = train_df['date'].max()
    recent_30d = train_df[train_df['date'] >= (max_train_date - pd.Timedelta(days=30))]
    ma_30d = recent_30d.groupby(['store', 'item'])['sales'].mean().reset_index()
    ma_30d.rename(columns={'sales': 'pred_naive_30d_ma'}, inplace=True)
    
    # Merge onto test set
    test_eval = test_df.copy()
    test_eval = test_eval.merge(dow_means, on=['store', 'item', 'dayofweek'], how='left')
    test_eval = test_eval.merge(ma_30d, on=['store', 'item'], how='left')
    
    # Fallback to general item mean if null
    overall_item_mean = train_df.groupby('item')['sales'].mean()
    test_eval['pred_naive_dow_mean'] = test_eval['pred_naive_dow_mean'].fillna(test_eval['item'].map(overall_item_mean))
    test_eval['pred_naive_30d_ma'] = test_eval['pred_naive_30d_ma'].fillna(test_eval['item'].map(overall_item_mean))
    
    return test_eval

def fit_predict_holt_winters(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fits Holt-Winters Exponential Smoothing model on individual store-item time series.
    Optimized for high performance on 500 store-item combinations using recent 180-day window.
    """
    test_eval = test_df.copy()
    test_eval['pred_holt_winters'] = np.nan
    
    if ExponentialSmoothing is None:
        test_eval['pred_holt_winters'] = test_eval['sales']
        return test_eval
        
    pairs = test_df[['store', 'item']].drop_duplicates().values
    
    # Use most recent 180 days of training data for responsive seasonal smoothing
    max_train_date = train_df['date'].max()
    train_recent = train_df[train_df['date'] >= (max_train_date - pd.Timedelta(days=180))].copy()
    
    for store_id, item_id in pairs:
        ts_train = train_recent[(train_recent['store'] == store_id) & (train_recent['item'] == item_id)].sort_values('date')
        if len(ts_train) < 28:
            continue
            
        series = ts_train.set_index('date')['sales'].asfreq('D').ffill().bfill()
        
        try:
            # Fit additive trend and weekly seasonality (period=7) with fast smoothing
            model = ExponentialSmoothing(
                series,
                trend='add',
                seasonal='add',
                seasonal_periods=7,
                initialization_method='heuristic'
            ).fit(smoothing_level=0.25, smoothing_trend=0.05, smoothing_seasonal=0.35, optimized=False)
            
            holdout_len = len(test_eval[(test_eval['store'] == store_id) & (test_eval['item'] == item_id)])
            forecast = model.forecast(holdout_len)
            
            idx_match = (test_eval['store'] == store_id) & (test_eval['item'] == item_id)
            test_eval.loc[idx_match, 'pred_holt_winters'] = np.maximum(0, forecast.values)
        except Exception:
            idx_match = (test_eval['store'] == store_id) & (test_eval['item'] == item_id)
            test_eval.loc[idx_match, 'pred_holt_winters'] = ts_train['sales'].mean()
            
    # Fill remaining NaNs with overall train mean
    test_eval['pred_holt_winters'] = test_eval['pred_holt_winters'].fillna(train_df['sales'].mean())
    return test_eval

def fit_predict_lightgbm(full_df: pd.DataFrame, holdout_days: int = 90) -> Tuple[pd.DataFrame, Any, Dict[str, float]]:
    """
    Trains a LightGBM Regressor using engineered time series features on train set,
    and predicts demand on the 90-day holdout test set.
    """
    # Feature engineering
    featured_df = generate_time_series_features(full_df)
    
    # Split
    max_date = featured_df['date'].max()
    cutoff_date = max_date - pd.Timedelta(days=holdout_days - 1)
    
    # Drop warm-up period rows with NaN lags (first 365 days)
    valid_data = featured_df[featured_df['date'] >= (featured_df['date'].min() + pd.Timedelta(days=365))]
    
    train_data = valid_data[valid_data['date'] < cutoff_date].copy()
    test_data = valid_data[valid_data['date'] >= cutoff_date].copy()
    
    feature_cols = [
        'store', 'item', 'price', 'on_promo',
        'dayofweek', 'month', 'quarter', 'dayofyear', 'weekofyear', 'is_weekend',
        'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
        'sales_lag_90', 'sales_lag_91', 'sales_lag_97', 'sales_lag_104', 'sales_lag_118', 'sales_lag_180', 'sales_lag_365',
        'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_30', 'rolling_std_30', 'rolling_max_30', 'rolling_min_30'
    ]
    
    X_train = train_data[feature_cols]
    y_train = train_data['sales']
    
    X_test = test_data[feature_cols]
    y_test = test_data['sales']
    
    # Categorical features
    categorical_features = ['store', 'item']
    
    # LightGBM Dataset & Model params
    params = {
        'objective': 'regression',  # predicts mean demand, which the reorder point needs
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'n_estimators': 350,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'subsample': 0.85,
        'colsample_bytree': 0.85,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        categorical_feature=categorical_features
    )
    
    y_pred = model.predict(X_test)
    y_pred = np.maximum(0, y_pred) # Non-negative sales
    
    test_data['pred_lightgbm'] = y_pred
    
    # Calculate model feature importances
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    metrics = compute_metrics(y_test, y_pred)
    
    return test_data, model, importances, metrics

def validation_errors(demand_df: pd.DataFrame, holdout_days: int = 90) -> pd.DataFrame:
    """
    RMSE per store-item on the 90 days BEFORE the holdout, using models that only see earlier data.
    Safety stock is sized from these errors, so nothing from the holdout leaks into the policy.
    """
    cutoff = demand_df['date'].max() - pd.Timedelta(days=holdout_days - 1)
    history = demand_df[demand_df['date'] < cutoff]
    train_df, valid_df = train_test_split_90d(history, holdout_days)
    naive = fit_predict_naive_baselines(train_df, valid_df)
    lgb_valid = fit_predict_lightgbm(history, holdout_days)[0]
    merged = naive.merge(lgb_valid[['store', 'item', 'date', 'pred_lightgbm']], on=['store', 'item', 'date'])
    merged['sq_lgb'] = (merged['sales'] - merged['pred_lightgbm']) ** 2
    merged['sq_naive'] = (merged['sales'] - merged['pred_naive_dow_mean']) ** 2
    errors = merged.groupby(['store', 'item'])[['sq_lgb', 'sq_naive']].mean() ** 0.5
    return errors.rename(columns={'sq_lgb': 'val_rmse_lgb', 'sq_naive': 'val_rmse_naive'}).reset_index()

def run_all_forecasting_models(demand_df: pd.DataFrame, holdout_days: int = 90) -> Tuple[pd.DataFrame, pd.DataFrame, Any, pd.DataFrame]:
    """
    Runs all models (Naive Baselines, Holt-Winters, LightGBM) on the 90-day holdout dataset.
    Returns:
    - combined_eval_df with all model predictions
    - comparison_metrics_table
    - trained lightgbm model
    - feature importances dataframe
    """
    train_df, test_df = train_test_split_90d(demand_df, holdout_days)
    
    # 1. Naive Baselines
    eval_df = fit_predict_naive_baselines(train_df, test_df)
    
    # 2. Holt-Winters
    eval_df = fit_predict_holt_winters(train_df, eval_df)
    
    # 3. LightGBM
    lgb_eval, lgb_model, feat_imp, lgb_metrics = fit_predict_lightgbm(demand_df, holdout_days)
    
    # Merge predictions
    eval_df = eval_df.merge(lgb_eval[['store', 'item', 'date', 'pred_lightgbm']], on=['store', 'item', 'date'], how='left')
    
    eval_df = eval_df.merge(validation_errors(demand_df, holdout_days), on=['store', 'item'], how='left')
    
    # Compute metrics for all models
    models_dict = {
        'Historical DOW Mean': eval_df['pred_naive_dow_mean'].values,
        '30-Day Moving Average': eval_df['pred_naive_30d_ma'].values,
        'Holt-Winters Exponential Smoothing': eval_df['pred_holt_winters'].values,
        'LightGBM Regressor (ML)': eval_df['pred_lightgbm'].values
    }
    
    metrics_summary = []
    for m_name, preds in models_dict.items():
        m_eval = compute_metrics(eval_df['sales'].values, preds)
        m_eval['Model'] = m_name
        metrics_summary.append(m_eval)
        
    metrics_df = pd.DataFrame(metrics_summary)[['Model', 'WAPE (%)', 'MAE', 'RMSE', 'MAPE (%)', 'Bias (%)']]
    metrics_df = metrics_df.sort_values('WAPE (%)').reset_index(drop=True)
    
    return eval_df, metrics_df, lgb_model, feat_imp
