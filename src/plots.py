"""
Plots Module for Churn Risk Dashboard

This module provides visualization functions using streamlit-echarts for:
- Trend charts with KPIs
- Risk distribution (pie/bar charts)
- Geographic maps
- Predictive analytics
- User statistics
- Risk analysis and segmentation
- Strategy scenario analysis

Author: Churn Risk Dashboard Team
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Literal, Tuple
from pathlib import Path
from datetime import datetime, timedelta

from src.data_loader import (
    aggregate_monthly_metrics,
    calculate_churn_stats,
    get_risk_distribution,
    calculate_monthly_churn_from_transactions,
    calculate_current_churn_status
)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _validate_columns(df: pd.DataFrame, required_cols: List[str], function_name: str) -> None:
    """Validate that required columns exist in DataFrame."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"{function_name}: Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def _get_monthly_churn_rate(user_df: pd.DataFrame, date_col: str = 'first_transaction_date') -> pd.DataFrame:
    """Calculate monthly churn rate from user data."""
    if date_col not in user_df.columns:
        raise ValueError(f"Date column '{date_col}' not found in DataFrame")
    
    # Ensure date is datetime
    user_df = user_df.copy()
    user_df[date_col] = pd.to_datetime(user_df[date_col], errors='coerce')
    
    # Extract year-month
    user_df['year_month'] = user_df[date_col].dt.to_period('M')
    
    # Calculate monthly churn rate
    monthly_churn = user_df.groupby('year_month').agg({
        'churn': ['sum', 'count', 'mean']
    }).reset_index()
    
    monthly_churn.columns = ['month', 'churned_users', 'total_users', 'churn_rate']
    monthly_churn['month'] = monthly_churn['month'].dt.to_timestamp()
    monthly_churn['churn_rate_pct'] = monthly_churn['churn_rate'] * 100
    
    # Calculate month-to-month change
    monthly_churn['change'] = monthly_churn['churn_rate_pct'].diff()
    monthly_churn['change_pct'] = monthly_churn['churn_rate_pct'].pct_change() * 100
    
    return monthly_churn.sort_values('month')


# ============================================================================
# TREND CHARTS WITH KPIs
# ============================================================================

def plot_monthly_churn_increase(
    transaction_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """
    Plot monthly churn rate % trend with KPI indicators (↑/↓ arrows).
    
    Uses transaction data to calculate churn based on 42-day inactivity threshold,
    matching the methodology from actividad6.ipynb.
    
    Args:
        transaction_df: Transaction DataFrame with 'fechaf' and 'id_user' columns
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart
    """
    _validate_columns(transaction_df, ['fechaf', 'id_user'], 'plot_monthly_churn_increase')
    
    # Calculate monthly churn from transactions using 42-day threshold
    monthly_churn = calculate_monthly_churn_from_transactions(transaction_df)
    
    if len(monthly_churn) == 0:
        return {
            "title": {"text": "Monthly Churn Rate Increase", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Churn Rate (%)"},
            "series": [{"type": "line", "data": []}]
        }
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn['month']]
    churn_rates = monthly_churn['churn_rate_pct'].round(2).tolist()
    changes = monthly_churn['change'].round(2).tolist()
    
    if debug:
        print(f"[DEBUG] Monthly churn data: {len(monthly_churn)} months")
        print(f"[DEBUG] Churn rates: {churn_rates}")
        print(f"[DEBUG] Changes: {changes}")
    
    # Create annotations for KPI indicators
    mark_points = []
    for i, change in enumerate(changes[1:], 1):  # Skip first (no change)
        if pd.notna(change):
            mark_points.append({
                "name": f"{'↑' if change > 0 else '↓'} {abs(change):.2f}%",
                "coord": [i, churn_rates[i]],
                "itemStyle": {"color": "#DC3545" if change > 0 else "#28A745"}
            })
    
    options = {
        "title": {
            "text": "Monthly Churn Rate Increase",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: {c}%"
        },
        "xAxis": {
            "type": "category",
            "data": months,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "axisLabel": {"formatter": "{value}%"}
        },
        "series": [{
            "name": "Churn Rate",
            "type": "line",
            "data": churn_rates,
            "smooth": True,
            "itemStyle": {"color": "#E74C3C"},
            "lineStyle": {"width": 3},
            "markPoint": {
                "data": mark_points,
                "label": {"show": True, "position": "top"}
            }
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
    }
    
    return options


def plot_monthly_transactions_increase(
    transaction_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """
    Plot monthly transaction count growth with average increase rate.
    
    Args:
        transaction_df: Transaction DataFrame with 'fechaf' and 'trnx' columns
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart
    """
    _validate_columns(transaction_df, ['fechaf'], 'plot_monthly_transactions_increase')
    
    monthly = aggregate_monthly_metrics(transaction_df)
    
    if len(monthly) == 0:
        return {
            "title": {"text": "Monthly Transactions Increase", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Transactions"},
            "series": [{"type": "line", "data": []}]
        }
    
    months = [str(m.strftime('%Y-%m')) for m in monthly['month']]
    transactions = monthly['total_transactions'].tolist()
    
    # Calculate month-to-month change
    changes = monthly['total_transactions'].diff().tolist()
    change_pcts = monthly['total_transactions'].pct_change() * 100
    
    if debug:
        print(f"[DEBUG] Monthly transactions: {len(monthly)} months")
        print(f"[DEBUG] Transactions: {transactions}")
        print(f"[DEBUG] Average increase: {change_pcts.mean():.2f}%")
    
    # Calculate average increase
    avg_increase = change_pcts.dropna().mean()
    
    options = {
        "title": {
            "text": f"Monthly Transactions Increase (Avg: {avg_increase:.2f}%)",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: {c}"
        },
        "xAxis": {
            "type": "category",
            "data": months,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": "Transaction Count"
        },
        "series": [{
            "name": "Transactions",
            "type": "line",
            "data": transactions,
            "smooth": True,
            "itemStyle": {"color": "#3498DB"},
            "lineStyle": {"width": 3},
            "areaStyle": {"opacity": 0.3}
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
    }
    
    return options


def plot_monthly_avg_amount_per_user(
    transaction_df: pd.DataFrame,
    user_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """
    Plot average transaction amount per user trend.
    
    Args:
        transaction_df: Transaction DataFrame with 'fechaf' and 'amount' columns
        user_df: User DataFrame with 'id_user' column
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart
    """
    _validate_columns(transaction_df, ['fechaf', 'amount', 'id_user'], 'plot_monthly_avg_amount_per_user')
    
    # Ensure date is datetime
    transaction_df = transaction_df.copy()
    transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
    transaction_df['year_month'] = transaction_df['fechaf'].dt.to_period('M')
    
    # Calculate monthly metrics
    monthly = transaction_df.groupby('year_month').agg({
        'amount': 'sum',
        'id_user': 'nunique'
    }).reset_index()
    
    monthly.columns = ['month', 'total_amount', 'unique_users']
    monthly['month'] = monthly['month'].dt.to_timestamp()
    monthly['avg_amount_per_user'] = monthly['total_amount'] / monthly['unique_users']
    
    # Calculate month-to-month change
    monthly['change'] = monthly['avg_amount_per_user'].diff()
    monthly['change_pct'] = monthly['avg_amount_per_user'].pct_change() * 100
    
    if len(monthly) == 0:
        return {
            "title": {"text": "Monthly Avg Amount per User", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Amount"},
            "series": [{"type": "line", "data": []}]
        }
    
    months = [str(m.strftime('%Y-%m')) for m in monthly['month']]
    amounts = monthly['avg_amount_per_user'].round(2).tolist()
    avg_increase = monthly['change_pct'].dropna().mean()
    
    if debug:
        print(f"[DEBUG] Monthly avg amount: {len(monthly)} months")
        print(f"[DEBUG] Average increase: {avg_increase:.2f}%")
    
    options = {
        "title": {
            "text": f"Monthly Avg Amount per User (Avg Increase: {avg_increase:.2f}%)",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: ${c}"
        },
        "xAxis": {
            "type": "category",
            "data": months,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": "Amount ($)",
            "axisLabel": {"formatter": "${value}"}
        },
        "series": [{
            "name": "Avg Amount per User",
            "type": "line",
            "data": amounts,
            "smooth": True,
            "itemStyle": {"color": "#9B59B6"},
            "lineStyle": {"width": 3}
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
    }
    
    return options


# ============================================================================
# DISTRIBUTION & RISK ANALYSIS
# ============================================================================

def plot_risk_distribution_pie(
    user_df: pd.DataFrame,
    probability_col: str = 'xgb_probability',
    debug: bool = False
) -> Dict:
    """
    Plot risk distribution as pie chart (PRIMARY visualization).
    
    Args:
        user_df: User DataFrame with probability column
        probability_col: Name of probability column (default: 'xgb_probability')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for pie chart
    """
    if probability_col not in user_df.columns:
        raise ValueError(f"Probability column '{probability_col}' not found")
    
    risk_dist = get_risk_distribution(user_df, probability_col=probability_col)
    
    if len(risk_dist) == 0:
        return {
            "title": {"text": "Risk Distribution", "left": "center"},
            "series": [{"type": "pie", "data": []}]
        }
    
    # Prepare data for pie chart
    pie_data = []
    colors = {'Low Risk': '#28A745', 'Medium Risk': '#FFC107', 'High Risk': '#DC3545'}
    
    for _, row in risk_dist.iterrows():
        tier = row['risk_tier']
        count = int(row['count'])
        pct = row['percentage']
        pie_data.append({
            "value": count,
            "name": f"{tier}\n({pct:.1f}%)",
            "itemStyle": {"color": colors.get(tier, '#95A5A6')}
        })
    
    if debug:
        print(f"[DEBUG] Risk distribution: {risk_dist.to_dict('records')}")
    
    options = {
        "title": {
            "text": "Historical Client & Risk Distribution",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}<br/>Count: {c}<br/>Percentage: {d}%"
        },
        "legend": {
            "orient": "vertical",
            "left": "left"
        },
        "series": [{
            "name": "Risk Distribution",
            "type": "pie",
            "radius": ["40%", "70%"],
            "data": pie_data,
            "emphasis": {
                "itemStyle": {
                    "shadowBlur": 10,
                    "shadowOffsetX": 0,
                    "shadowColor": "rgba(0, 0, 0, 0.5)"
                }
            },
            "label": {
                "show": True,
                "formatter": "{b}\n{d}%"
            }
        }]
    }
    
    return options


def plot_current_churn_status_pie(
    user_df: pd.DataFrame,
    transaction_df: Optional[pd.DataFrame] = None,
    debug: bool = False
) -> Dict:
    """
    Plot current churn status as pie chart (Saved vs Churned).
    
    Uses 42-day inactivity threshold to determine churn status.
    
    Args:
        user_df: User DataFrame with id_user (and optionally days_last_to_global_last)
        transaction_df: Optional transaction DataFrame for calculation if days_last_to_global_last not available
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for pie chart
    """
    # Calculate current churn status
    churn_status_df = calculate_current_churn_status(user_df, transaction_df)
    
    if len(churn_status_df) == 0 or 'churn' not in churn_status_df.columns:
        return {
            "title": {"text": "Current Churn Status", "left": "center"},
            "series": [{"type": "pie", "data": []}]
        }
    
    # Calculate counts
    saved_users = (churn_status_df['churn'] == 0).sum()
    churned_users = (churn_status_df['churn'] == 1).sum()
    total_users = len(churn_status_df)
    
    # Calculate percentages
    saved_pct = (saved_users / total_users * 100) if total_users > 0 else 0
    churned_pct = (churned_users / total_users * 100) if total_users > 0 else 0
    
    if debug:
        print(f"[DEBUG] Churn status: Saved={saved_users} ({saved_pct:.1f}%), Churned={churned_users} ({churned_pct:.1f}%)")
    
    # Prepare data for pie chart
    pie_data = [
        {
            "value": int(saved_users),
            "name": f"Saved\n({saved_pct:.1f}%)",
            "itemStyle": {"color": "#28A745"}  # Green for saved
        },
        {
            "value": int(churned_users),
            "name": f"Churned\n({churned_pct:.1f}%)",
            "itemStyle": {"color": "#DC3545"}  # Red for churned
        }
    ]
    
    options = {
        "title": {
            "text": "Current Churn Status",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}<br/>Count: {c}<br/>Percentage: {d}%"
        },
        "legend": {
            "orient": "vertical",
            "left": "left"
        },
        "series": [{
            "name": "Churn Status",
            "type": "pie",
            "radius": ["40%", "70%"],
            "data": pie_data,
            "emphasis": {
                "itemStyle": {
                    "shadowBlur": 10,
                    "shadowOffsetX": 0,
                    "shadowColor": "rgba(0, 0, 0, 0.5)"
                }
            },
            "label": {
                "show": True,
                "formatter": "{b}\n{d}%"
            }
        }]
    }
    
    return options


def plot_risk_distribution_bar(
    user_df: pd.DataFrame,
    probability_col: str = 'xgb_probability',
    debug: bool = False
) -> Dict:
    """
    Plot risk distribution as bar chart with count and percentage.
    
    Args:
        user_df: User DataFrame with probability column
        probability_col: Name of probability column (default: 'xgb_probability')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for bar chart
    """
    if probability_col not in user_df.columns:
        raise ValueError(f"Probability column '{probability_col}' not found")
    
    risk_dist = get_risk_distribution(user_df, probability_col=probability_col)
    
    if len(risk_dist) == 0:
        return {
            "title": {"text": "Risk Distribution", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": [{"type": "bar", "data": []}]
        }
    
    tiers = risk_dist['risk_tier'].tolist()
    counts = risk_dist['count'].tolist()
    percentages = risk_dist['percentage'].round(1).tolist()
    
    if debug:
        print(f"[DEBUG] Risk distribution: {risk_dist.to_dict('records')}")
    
    options = {
        "title": {
            "text": "Risk Distribution Breakdown",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>Count: {c0}<br/>Percentage: {c1}%"
        },
        "xAxis": {
            "type": "category",
            "data": tiers
        },
        "yAxis": [
            {
                "type": "value",
                "name": "Count",
                "position": "left"
            },
            {
                "type": "value",
                "name": "Percentage",
                "position": "right",
                "axisLabel": {"formatter": "{value}%"}
            }
        ],
        "series": [
            {
                "name": "Count",
                "type": "bar",
                "data": counts,
                "itemStyle": {"color": "#3498DB"}
            },
            {
                "name": "Percentage",
                "type": "line",
                "yAxisIndex": 1,
                "data": percentages,
                "itemStyle": {"color": "#E74C3C"}
            }
        ],
        "grid": {"left": "10%", "right": "15%"}
    }
    
    return options


# ============================================================================
# GEOGRAPHIC VISUALIZATION
# ============================================================================

def plot_geographic_map(
    user_df: pd.DataFrame,
    metric: Literal['churn', 'amount', 'transactions', 'risk'] = 'churn',
    state_col: str = 'state',
    prediction_col: Optional[str] = None,
    probability_col: Optional[str] = None,
    debug: bool = False
) -> Dict:
    """
    Plot geographic map (choropleth) showing metric by state.
    Falls back to bar chart if map unavailable.
    
    Args:
        user_df: User DataFrame with state column
        metric: Metric to display ('churn', 'amount', 'transactions', 'risk')
        state_col: Column name for state (default: 'state')
        prediction_col: Column name for predictions (for risk metric)
        probability_col: Column name for probabilities (for risk metric)
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for map or bar chart
    """
    if state_col not in user_df.columns:
        raise ValueError(f"State column '{state_col}' not found")
    
    # Aggregate by state based on metric
    if metric == 'churn':
        if 'churn' not in user_df.columns:
            raise ValueError("'churn' column required for churn metric")
        state_data = user_df.groupby(state_col).agg({
            'churn': ['sum', 'count', 'mean']
        }).reset_index()
        state_data.columns = [state_col, 'churn_count', 'total_users', 'churn_rate']
        state_data['value'] = state_data['churn_rate'] * 100
        value_name = "Churn Rate (%)"
        
    elif metric == 'amount':
        if 'total_amount' not in user_df.columns:
            raise ValueError("'total_amount' column required for amount metric")
        state_data = user_df.groupby(state_col)['total_amount'].sum().reset_index()
        state_data['value'] = state_data['total_amount']
        value_name = "Total Amount ($)"
        
    elif metric == 'transactions':
        if 'total_trx' not in user_df.columns:
            raise ValueError("'total_trx' column required for transactions metric")
        state_data = user_df.groupby(state_col)['total_trx'].sum().reset_index()
        state_data['value'] = state_data['total_trx']
        value_name = "Total Transactions"
        
    elif metric == 'risk':
        if probability_col is None:
            probability_col = 'xgb_probability'
        if probability_col not in user_df.columns:
            raise ValueError(f"Probability column '{probability_col}' required for risk metric")
        
        # Calculate average risk probability by state
        state_data = user_df.groupby(state_col)[probability_col].mean().reset_index()
        state_data['value'] = state_data[probability_col] * 100
        value_name = "Average Risk (%)"
        
    else:
        raise ValueError(f"Invalid metric: {metric}. Must be 'churn', 'amount', 'transactions', or 'risk'")
    
    if len(state_data) == 0:
        return {
            "title": {"text": f"Geographic {metric.title()} Distribution", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": [{"type": "bar", "data": []}]
        }
    
    # Sort by value for bar chart fallback
    state_data = state_data.sort_values('value', ascending=False)
    
    states = state_data[state_col].tolist()
    values = state_data['value'].round(2).tolist()
    
    if debug:
        print(f"[DEBUG] Geographic data: {len(state_data)} states")
        print(f"[DEBUG] Metric: {metric}, Values range: {min(values):.2f} - {max(values):.2f}")
    
    # Use bar chart as fallback (echarts map requires additional setup)
    # Dashboard can upgrade to map later if needed
    options = {
        "title": {
            "text": f"Geographic {metric.title()} Distribution by State",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: {c}"
        },
        "xAxis": {
            "type": "category",
            "data": states,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": value_name
        },
        "series": [{
            "name": value_name,
            "type": "bar",
            "data": values,
            "itemStyle": {
                "color": {
                    "type": "linear",
                    "x": 0, "y": 0, "x2": 0, "y2": 1,
                    "colorStops": [
                        {"offset": 0, "color": "#DC3545"},  # Darker for higher
                        {"offset": 1, "color": "#95A5A6"}   # Lighter for lower
                    ]
                }
            }
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
    }
    
    return options


# ============================================================================
# PREDICTIVE ANALYTICS
# ============================================================================

def plot_churn_trend_with_predictions(
    user_df: pd.DataFrame,
    transaction_df: pd.DataFrame,
    future_months: int = 3,
    model_type: Literal['xgb', 'nn', 'both'] = 'xgb',
    date_col: str = 'first_transaction_date',
    debug: bool = False
) -> Dict:
    """
    Plot historical churn trend with predicted future months.
    
    Args:
        user_df: User DataFrame with churn and date columns
        transaction_df: Transaction DataFrame for context
        future_months: Number of future months to predict (default: 3)
        model_type: Which model's predictions to use ('xgb', 'nn', 'both')
        date_col: Column name for date (default: 'first_transaction_date')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart with actual and predicted series
    """
    _validate_columns(user_df, ['churn', date_col], 'plot_churn_trend_with_predictions')
    
    # Get historical data
    monthly_churn = _get_monthly_churn_rate(user_df, date_col)
    
    if len(monthly_churn) == 0:
        return {
            "title": {"text": "Churn Trend with Predictions", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": []
        }
    
    # Get last month and churn rate
    last_month = monthly_churn['month'].max()
    last_churn_rate = monthly_churn['churn_rate_pct'].iloc[-1]
    
    # Calculate trend (simple linear trend from last 3 months)
    recent_trend = monthly_churn['churn_rate_pct'].tail(3).mean()
    trend_change = monthly_churn['churn_rate_pct'].tail(3).diff().mean()
    
    # Generate predicted months
    predicted_months = []
    predicted_values = []
    
    for i in range(1, future_months + 1):
        next_month = last_month + pd.DateOffset(months=i)
        predicted_months.append(str(next_month.strftime('%Y-%m')))
        # Simple prediction: use trend
        predicted_value = last_churn_rate + (trend_change * i)
        predicted_values.append(max(0, predicted_value))  # Don't go negative
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn['month']]
    churn_rates = monthly_churn['churn_rate_pct'].round(2).tolist()
    
    if debug:
        print(f"[DEBUG] Historical: {len(months)} months")
        print(f"[DEBUG] Predictions: {future_months} months")
        print(f"[DEBUG] Last churn rate: {last_churn_rate:.2f}%")
        print(f"[DEBUG] Predicted values: {predicted_values}")
    
    # Combine historical and predicted
    all_months = months + predicted_months
    all_values_actual = churn_rates + [None] * future_months
    all_values_predicted = [None] * len(months) + predicted_values
    
    options = {
        "title": {
            "text": "Churn Monthly Trend with Predictions",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis"
        },
        "legend": {
            "data": ["Historical Churn", "Predicted Churn"],
            "top": "10%"
        },
        "xAxis": {
            "type": "category",
            "data": all_months,
            "axisLabel": {"rotate": 45},
            "boundaryGap": False
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "axisLabel": {"formatter": "{value}%"}
        },
        "series": [
            {
                "name": "Historical Churn",
                "type": "line",
                "data": all_values_actual,
                "itemStyle": {"color": "#3498DB"},
                "lineStyle": {"width": 3, "type": "solid"}
            },
            {
                "name": "Predicted Churn",
                "type": "line",
                "data": all_values_predicted,
                "itemStyle": {"color": "#E74C3C"},
                "lineStyle": {"width": 3, "type": "dashed"}
            }
        ],
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
    }
    
    return options


# ============================================================================
# USER STATISTICS
# ============================================================================

def get_user_statistics(
    user_df: pd.DataFrame,
    prediction_col: str = 'xgb_prediction',
    probability_col: str = 'xgb_probability',
    debug: bool = False
) -> Dict:
    """
    Get user statistics for KPI cards.
    
    Args:
        user_df: User DataFrame with predictions
        prediction_col: Column name for predictions (default: 'xgb_prediction')
        probability_col: Column name for probabilities (default: 'xgb_probability')
        debug: If True, print debug information
        
    Returns:
        Dict with statistics: total_users, predicted_safe, predicted_at_risk, at_risk_percentage
    """
    if prediction_col not in user_df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found")
    
    total_users = len(user_df)
    predicted_at_risk = user_df[prediction_col].sum() if user_df[prediction_col].dtype == bool else (user_df[prediction_col] == True).sum()
    predicted_safe = total_users - predicted_at_risk
    at_risk_percentage = (predicted_at_risk / total_users * 100) if total_users > 0 else 0
    
    # Average risk probability
    avg_risk_probability = 0
    if probability_col in user_df.columns:
        avg_risk_probability = user_df[probability_col].mean() * 100
    
    stats = {
        "total_users": int(total_users),
        "predicted_safe": int(predicted_safe),
        "predicted_at_risk": int(predicted_at_risk),
        "at_risk_percentage": round(at_risk_percentage, 2),
        "avg_risk_probability": round(avg_risk_probability, 2)
    }
    
    if debug:
        print(f"[DEBUG] User statistics: {stats}")
    
    return stats


# ============================================================================
# RISK ANALYSIS & SEGMENTATION
# ============================================================================

def plot_user_risk_analysis(
    user_df: pd.DataFrame,
    prediction_col: str = 'xgb_prediction',
    probability_col: str = 'xgb_probability',
    debug: bool = False
) -> Dict:
    """
    Analyze why users were classified as churn - feature breakdown.
    
    Args:
        user_df: User DataFrame with predictions
        prediction_col: Column name for predictions (default: 'xgb_prediction')
        probability_col: Column name for probabilities (default: 'xgb_probability')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for grouped bar chart
    """
    if prediction_col not in user_df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found")
    
    # Filter at-risk users
    at_risk = user_df[user_df[prediction_col] == True] if user_df[prediction_col].dtype == bool else user_df[user_df[prediction_col] == 1]
    
    if len(at_risk) == 0:
        return {
            "title": {"text": "User Risk Analysis", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": []
        }
    
    # Analyze by key features
    segments = {}
    segment_cols = ['share_tier', 'gender', 'usertype', 'occupation', 'creationflow', 'antiguedad_categoria']
    
    for col in segment_cols:
        if col in at_risk.columns:
            segment_counts = at_risk[col].value_counts().to_dict()
            segments[col] = segment_counts
    
    if debug:
        print(f"[DEBUG] Risk analysis segments: {list(segments.keys())}")
        print(f"[DEBUG] At-risk users: {len(at_risk)}")
    
    # Use share_tier as primary breakdown (most important)
    if 'share_tier' in segments:
        tiers = list(segments['share_tier'].keys())
        counts = [segments['share_tier'][t] for t in tiers]
        
        options = {
            "title": {
                "text": "User At Risk Analysis by Tier",
                "left": "center",
                "textStyle": {"fontSize": 16, "fontWeight": "bold"}
            },
            "tooltip": {
                "trigger": "axis",
                "formatter": "{b}<br/>At Risk Users: {c}"
            },
            "xAxis": {
                "type": "category",
                "data": [str(t) for t in tiers]
            },
            "yAxis": {
                "type": "value",
                "name": "At Risk Users"
            },
            "series": [{
                "name": "At Risk Users",
                "type": "bar",
                "data": counts,
                "itemStyle": {"color": "#E74C3C"}
            }],
            "grid": {"left": "10%", "right": "10%"}
        }
        
        return options
    
    # Fallback if no share_tier
    return {
        "title": {"text": "User Risk Analysis", "left": "center"},
        "xAxis": {"type": "category", "data": []},
        "yAxis": {"type": "value"},
        "series": []
    }


def plot_churn_segmentation(
    user_df: pd.DataFrame,
    prediction_col: str = 'xgb_prediction',
    segment_col: str = 'share_tier',
    debug: bool = False
) -> Dict:
    """
    Multi-dimensional segmentation analysis.
    
    Args:
        user_df: User DataFrame with predictions
        prediction_col: Column name for predictions (default: 'xgb_prediction')
        segment_col: Column to segment by (default: 'share_tier')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for bar chart
    """
    if prediction_col not in user_df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found")
    if segment_col not in user_df.columns:
        raise ValueError(f"Segment column '{segment_col}' not found")
    
    # Calculate churn rate by segment
    segmentation = user_df.groupby(segment_col).agg({
        prediction_col: ['sum', 'count', 'mean']
    }).reset_index()
    
    segmentation.columns = [segment_col, 'churned', 'total', 'churn_rate']
    segmentation['churn_rate_pct'] = segmentation['churn_rate'] * 100
    segmentation = segmentation.sort_values('churn_rate_pct', ascending=False)
    
    if len(segmentation) == 0:
        return {
            "title": {"text": f"Churn Segmentation by {segment_col}", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": [{"type": "bar", "data": []}]
        }
    
    segments = [str(s) for s in segmentation[segment_col]]
    churn_rates = segmentation['churn_rate_pct'].round(2).tolist()
    
    if debug:
        print(f"[DEBUG] Segmentation by {segment_col}: {len(segmentation)} segments")
    
    options = {
        "title": {
            "text": f"Churn Segmentation by {segment_col}",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>Churn Rate: {c}%"
        },
        "xAxis": {
            "type": "category",
            "data": segments,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "axisLabel": {"formatter": "{value}%"}
        },
        "series": [{
            "name": "Churn Rate",
            "type": "bar",
            "data": churn_rates,
            "itemStyle": {"color": "#E74C3C"}
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
    }
    
    return options


# ============================================================================
# STRATEGY SCENARIOS
# ============================================================================

def plot_churn_tendency_with_strategies(
    user_df: pd.DataFrame,
    transaction_df: pd.DataFrame,
    strategies: Optional[List[Dict]] = None,
    date_col: str = 'first_transaction_date',
    future_months: int = 6,
    debug: bool = False
) -> Dict:
    """
    Plot churn tendency with strategy scenario predictions.
    
    Args:
        user_df: User DataFrame with churn and date columns
        transaction_df: Transaction DataFrame for context
        strategies: List of strategy dicts with 'name' and 'reduction_pct' (default: None)
        date_col: Column name for date (default: 'first_transaction_date')
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart with multiple strategy lines
    """
    _validate_columns(user_df, ['churn', date_col], 'plot_churn_tendency_with_strategies')
    
    # Get historical data
    monthly_churn = _get_monthly_churn_rate(user_df, date_col)
    
    if len(monthly_churn) == 0:
        return {
            "title": {"text": "Churn Tendency with Strategies", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value"},
            "series": []
        }
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn['month']]
    baseline_rates = monthly_churn['churn_rate_pct'].round(2).tolist()
    last_rate = baseline_rates[-1]
    
    # Default strategies if none provided
    if strategies is None:
        strategies = [
            {"name": "Strategy 1: Tier 1 Retention", "reduction_pct": 10},
            {"name": "Strategy 2: High-Risk Intervention", "reduction_pct": 20},
            {"name": "Strategy 3: Comprehensive Campaign", "reduction_pct": 30}
        ]
    
    # Calculate strategy scenarios (projected future months)
    strategy_series = []
    
    for strategy in strategies:
        reduction = strategy['reduction_pct'] / 100
        projected_rates = []
        
        for i in range(future_months):
            # Apply reduction to projected rate
            projected_rate = last_rate * (1 - reduction * (i + 1) / future_months)
            projected_rates.append(max(0, projected_rate))
        
        strategy_series.append({
            "name": strategy['name'],
            "data": [None] * len(months) + projected_rates,
            "type": "line",
            "lineStyle": {"type": "dashed", "width": 2}
        })
    
    if debug:
        print(f"[DEBUG] Strategies: {len(strategies)}")
        print(f"[DEBUG] Baseline last rate: {last_rate:.2f}%")
    
    # Extend months for projections
    last_month = monthly_churn['month'].max()
    future_month_labels = []
    for i in range(1, future_months + 1):
        next_month = last_month + pd.DateOffset(months=i)
        future_month_labels.append(str(next_month.strftime('%Y-%m')))
    
    all_months = months + future_month_labels
    
    # Baseline series - cyan/light blue for historical
    baseline_series = {
        "name": "Historical Baseline",
        "type": "line",
        "data": baseline_rates + [None] * future_months,
        "itemStyle": {"color": "#5DADE2"},  # Cyan/light blue
        "lineStyle": {"width": 3, "type": "solid"}
    }
    
    # Color palette for strategies - match with card colors
    # Map strategy names to colors
    strategy_color_map = {
        "Strategy for Calls": "#3498DB",  # Blue (COLORS['info'])
        "Strategy for Transaction": "#2C3E50",  # Darker blue
        "All together": "#27AE60",  # Green (COLORS['success'])
        "Strategy 1: Tier 1 Retention": "#E74C3C",  # Red
        "Strategy 2: High-Risk Intervention": "#F39C12",  # Orange
        "Strategy 3: Comprehensive Campaign": "#27AE60"  # Green
    }
    
    for i, series in enumerate(strategy_series):
        strategy_name = series["name"]
        # Use mapped color if available, otherwise use default palette
        if strategy_name in strategy_color_map:
            series["itemStyle"] = {"color": strategy_color_map[strategy_name]}
        else:
            default_colors = ["#E74C3C", "#F39C12", "#27AE60", "#9B59B6", "#1ABC9C"]
            series["itemStyle"] = {"color": default_colors[i % len(default_colors)]}
    
    options = {
        "title": {
            "text": "Churn Monthly Tendency with Strategy Predictions",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis"
        },
        "legend": {
            "data": ["Historical Baseline"] + [s["name"] for s in strategy_series],
            "top": "10%"
        },
        "xAxis": {
            "type": "category",
            "data": all_months,
            "axisLabel": {"rotate": 45},
            "boundaryGap": False
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "axisLabel": {"formatter": "{value}%"}
        },
        "series": [baseline_series] + strategy_series,
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
    }
    
    return options

