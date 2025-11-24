"""
Churn Risk Dashboard - Main Application

Three-page Streamlit dashboard for churn risk prediction and analysis.
Professional, clean design with NO emojis.

Pages:
1. Overview & KPIs
2. Risk Analysis  
3. Predictions & Scenarios

Author: Churn Risk Dashboard Team
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

# Import our modules
from src.data_loader import (
    load_user_data, load_transaction_data,
    aggregate_monthly_metrics, calculate_churn_stats
)
from src.inference import predict_churn
from src.plots import (
    plot_monthly_churn_increase, plot_monthly_transactions_increase,
    plot_monthly_avg_amount_per_user, plot_risk_distribution_pie,
    plot_current_churn_status_pie, plot_risk_distribution_bar, plot_geographic_map,
    plot_churn_trend_with_predictions, get_user_statistics,
    plot_user_risk_analysis, plot_churn_segmentation,
    plot_churn_tendency_with_strategies
)
from src.layout import (
    apply_dashboard_css, initialize_session_state,
    sidebar_title, sidebar_page_navigation, sidebar_filters, sidebar_info,
    page_header, section_header, kpi_summary_cards,
    chart_container, two_column_charts, three_column_charts,
    file_uploader_section, styled_dataframe, top_n_table,
    success_message, error_message, info_message, warning_message,
    loading_spinner, vertical_space, divider
)


# ============================================================================
# DATA LOADING FUNCTIONS WITH FIXES
# ============================================================================

@st.cache_data(show_spinner=False)
def load_and_predict_data(user_file_path: str, model_type: str = 'both') -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load data and run predictions with proper column name handling.
    
    CRITICAL FIX: Adds unified column names (churn_prediction, churn_probability)
    to ensure compatibility between inference.py output and plots.py/data_loader.py expectations.
    
    Args:
        user_file_path: Path to user data file
        model_type: 'both', 'xgboost', or 'neural_network'
        
    Returns:
        Tuple of (predictions_df, error_message)
    """
    try:
        # Run predictions
        df = predict_churn(
            user_data_path=user_file_path,
            model_type=model_type
        )
        
        # CRITICAL FIX: Add unified column names for compatibility
        # inference.py returns: xgb_prediction, xgb_probability, nn_prediction, nn_probability
        # data_loader.get_risk_distribution() expects: churn_prediction, churn_probability
        # This ensures both naming conventions work!
        
        if 'xgb_probability' in df.columns and 'churn_prediction' not in df.columns:
            df['churn_prediction'] = df['xgb_prediction']
            df['churn_probability'] = df['xgb_probability']
        elif 'nn_probability' in df.columns and 'churn_prediction' not in df.columns:
            df['churn_prediction'] = df['nn_prediction']
            df['churn_probability'] = df['nn_probability']
        
        return df, None
        
    except FileNotFoundError as e:
        return None, f"File not found: {str(e)}"
    except Exception as e:
        return None, f"Error loading data: {str(e)}"


@st.cache_data(show_spinner=False)
def load_transaction_data_safe(file_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Safely load transaction data with size/memory handling.
    
    Transaction file (combined_transactions (1).csv) is >200MB, so we need
    careful handling to avoid memory issues.
    
    Args:
        file_path: Path to transaction data file
        
    Returns:
        Tuple of (transaction_df, warning_message)
    """
    try:
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            return None, "Transaction file not found"
        
        # Check file size first
        file_size_mb = file_path_obj.stat().st_size / (1024 * 1024)
        
        if file_size_mb > 500:  # Skip if > 500MB
            return None, f"Transaction file too large ({file_size_mb:.0f}MB), skipping trends"
        
        # Load with sampling for large files
        if file_size_mb > 100:
            # Sample for large files to avoid memory issues
            df = pd.read_csv(file_path, nrows=100000)
            
            # CRITICAL FIX: Convert fechaf to datetime immediately
            if 'fechaf' in df.columns:
                df['fechaf'] = pd.to_datetime(df['fechaf'], errors='coerce')
                valid_dates = df['fechaf'].notna().sum()
                print(f"[INFO] Converted fechaf to datetime. Valid dates: {valid_dates:,} out of {len(df):,}")
                if valid_dates == 0:
                    return None, "No valid dates found in transaction data. Check date format."
            else:
                return None, "Column 'fechaf' not found in transaction data"
            
            warning_msg = f"Large file ({file_size_mb:.0f}MB), using sample of 100K rows for performance"
            return df, warning_msg
        else:
            df = load_transaction_data(file_path)
            return df, None
            
    except Exception as e:
        return None, f"Could not load transactions: {str(e)}"


# ============================================================================
# PAGE 1: OVERVIEW & KPIs
# ============================================================================

def render_page_overview(df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None):
    """
    Render Page 1: Overview & KPIs.
    
    Displays:
    - 4 KPI summary cards (Total Users, Safe, At-Risk, At-Risk %)
    - Churn monthly average increase
    - Monthly transactions increase
    - Monthly avg amount per user
    - Historical client & risk distribution (PRIMARY pie chart)
    """
    page_header("Overview & KPIs", "Dashboard Summary and Key Metrics")
    
    # ========== KPI CARDS ==========
    # Use xgb columns if available, otherwise fall back to unified columns
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    try:
        stats = get_user_statistics(df, prediction_col=pred_col, probability_col=prob_col)
        kpi_summary_cards(stats)
    except Exception as e:
        error_message(f"Could not generate KPI cards: {str(e)}")
    
    vertical_space(1)
    
    # ========== SIDE-BY-SIDE LAYOUT: MONTHLY TRENDS & RISK DISTRIBUTION ==========
    col_trends, col_risk = st.columns(2)  # Equal 50/50 split
    
    # LEFT COLUMN: Monthly Trends
    with col_trends:
        section_header("Monthly Trends", "Historical performance metrics")
        
        # Churn increase chart - REQUIRES transaction data (uses 42-day threshold)
        if transaction_df is not None:
            try:
                chart_opts = plot_monthly_churn_increase(transaction_df)
                chart_container("Churn Monthly Average Increase", chart_opts, height=400)
            except Exception as e:
                warning_message(f"Could not generate churn trend: {str(e)}")
        else:
            info_message("Churn trend chart requires transaction data. This chart shows monthly churn rates based on 42-day inactivity threshold.")
        
        vertical_space()
        
        # Transaction trends - REQUIRES transaction data
        if transaction_df is not None:
            try:
                trans_chart = plot_monthly_transactions_increase(transaction_df)
                amount_chart = plot_monthly_avg_amount_per_user(transaction_df, df)
                
                # Stack transaction charts vertically within the left column
                chart_container("Monthly Transactions Increase", trans_chart, height=350)
                vertical_space()
                chart_container("Monthly Avg Amount Per User", amount_chart, height=350)
            except Exception as e:
                warning_message(f"Could not generate transaction trends: {str(e)}")
        else:
            info_message("Transaction trends not available. Upload transaction data to see monthly trends.")
    
    # RIGHT COLUMN: Current Churn Status
    with col_risk:
        section_header("Current Churn Status", "Distribution of users by current churn status")
        
        try:
            pie_chart = plot_current_churn_status_pie(df, transaction_df)
            chart_container(
                "Current Churn Status", 
                pie_chart, 
                height=500,
                subtitle="Distribution of users by current churn status (42-day threshold)"
            )
        except Exception as e:
            error_message(f"Could not generate churn status: {str(e)}")


# ============================================================================
# PAGE 2: RISK ANALYSIS
# ============================================================================

def render_page_risk_analysis(df: pd.DataFrame):
    """
    Render Page 2: Risk Analysis & Segmentation.
    
    Displays:
    - Risk distribution bar chart
    - User at-risk analysis by tier
    - Churn segmentation (multi-dimensional)
    - Geographic map by state
    - Top at-risk users table
    """
    page_header("Risk Analysis", "Detailed Segmentation and Geographic Insights")
    
    # Determine which columns to use (flexible detection)
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # ========== RISK BREAKDOWN ==========
    section_header("Risk Distribution Breakdown")
    
    try:
        bar_chart = plot_risk_distribution_bar(df, probability_col=prob_col)
        chart_container("Risk by Category", bar_chart, height=400)
    except Exception as e:
        error_message(f"Could not generate risk breakdown: {str(e)}")
    
    vertical_space()
    divider()
    
    # ========== USER ANALYSIS ==========
    section_header("User Analysis", "Risk factors and segmentation")
    
    try:
        risk_analysis_chart = plot_user_risk_analysis(
            df, 
            prediction_col=pred_col, 
            probability_col=prob_col
        )
        segmentation_chart = plot_churn_segmentation(
            df, 
            prediction_col=pred_col, 
            probability_col=prob_col
        )
        
        two_column_charts(
            "User At-Risk Analysis by Tier",
            risk_analysis_chart,
            "Churn Segmentation",
            segmentation_chart,
            height=400
        )
    except Exception as e:
        error_message(f"Could not generate analysis charts: {str(e)}")
    
    vertical_space()
    divider()
    
    # ========== GEOGRAPHIC ANALYSIS ==========
    section_header("Geographic Analysis", "Risk distribution by state")
    
    # Get metric type from filters
    metric_type = st.session_state.filters.get('metric_type', 'churn')
    
    # Determine which column to use for the selected metric
    if metric_type == 'risk' or metric_type == 'churn':
        metric_col = prob_col  # Use probability for risk
    elif metric_type == 'amount':
        metric_col = 'total_amount' if 'total_amount' in df.columns else prob_col
    elif metric_type == 'transactions':
        metric_col = 'total_trx' if 'total_trx' in df.columns else prob_col
    else:
        metric_col = 'churn' if 'churn' in df.columns else prob_col
    
    try:
        geo_chart = plot_geographic_map(df, metric_col=metric_col, state_col='state')
        chart_container(
            f"Geographic Map - {metric_type.title()}", 
            geo_chart, 
            height=500,
            subtitle="Darker colors indicate higher values"
        )
    except Exception as e:
        error_message(f"Could not generate geographic map: {str(e)}")
    
    vertical_space()
    divider()
    
    # ========== TOP AT-RISK USERS TABLE ==========
    section_header("Top At-Risk Users")
    
    if prob_col in df.columns:
        try:
            # Select relevant columns for display
            display_cols = ['id_user', prob_col, pred_col]
            
            # Add optional columns if they exist
            optional_cols = ['state', 'total_amount', 'total_trx', 'usertype', 'share_tier']
            for col in optional_cols:
                if col in df.columns:
                    display_cols.append(col)
            
            # Get top 20 at-risk users
            top_risk_df = df[display_cols].sort_values(prob_col, ascending=False).head(20)
            
            # Format probability as percentage
            display_df = top_risk_df.copy()
            display_df[prob_col] = (display_df[prob_col] * 100).round(2).astype(str) + '%'
            
            styled_dataframe(display_df, title="Top 20 Users by Risk Probability")
            
        except Exception as e:
            error_message(f"Could not generate top users table: {str(e)}")
    else:
        info_message("Predictions not available for at-risk user list")


# ============================================================================
# PAGE 3: PREDICTIONS & SCENARIOS
# ============================================================================

def render_page_predictions(df: pd.DataFrame):
    """
    Render Page 3: Predictions & Strategy Scenarios.
    
    Displays:
    - Churn monthly trend with future predictions
    - Strategy scenario modeling (what-if analysis)
    - Prediction controls (horizon, parameters)
    - Export/download options
    """
    page_header("Predictions & Scenarios", "Future Forecasts and What-If Analysis")
    
    # ========== PREDICTIVE ANALYTICS ==========
    section_header("Predictive Analytics", "Historical trends with future forecasts")
    
    # Churn trend with predictions - REQUIRES 'churn' column for historical data
    if 'churn' in df.columns:
        try:
            pred_chart = plot_churn_trend_with_predictions(df, forecast_months=6)
            chart_container(
                "Churn Monthly Trend with Predictions", 
                pred_chart, 
                height=500,
                subtitle="Historical churn rates with 6-month forecast"
            )
        except Exception as e:
            warning_message(f"Could not generate prediction chart: {str(e)}")
    else:
        info_message(
            "Prediction trends require 'churn' column from historical data. "
            "This chart shows how churn rates have evolved and projects future trends."
        )
    
    vertical_space()
    divider()
    
    # ========== STRATEGY SCENARIOS ==========
    section_header("Strategy Scenarios", "Impact of different intervention strategies")
    
    # Strategy controls
    st.markdown("**Configure intervention strategies to see their impact on churn:**")
    vertical_space()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        base_reduction = st.slider(
            "Baseline Reduction %", 
            0, 50, 10, 
            key='base_red',
            help="Expected churn reduction with standard interventions"
        )
    
    with col2:
        aggressive_reduction = st.slider(
            "Aggressive Reduction %", 
            0, 70, 30, 
            key='agg_red',
            help="Expected churn reduction with intensive interventions"
        )
    
    with col3:
        forecast_horizon = st.selectbox(
            "Forecast Horizon (Months)", 
            [3, 6, 12], 
            index=1,
            help="How many months to forecast into the future"
        )
    
    vertical_space()
    
    # Generate strategy chart if we have historical churn data
    if 'churn' in df.columns:
        try:
            strategy_params = {
                'baseline_reduction': base_reduction / 100,
                'aggressive_reduction': aggressive_reduction / 100,
                'forecast_months': forecast_horizon
            }
            
            strategy_chart = plot_churn_tendency_with_strategies(df, **strategy_params)
            chart_container(
                "Churn Reduction Scenarios", 
                strategy_chart, 
                height=500,
                subtitle=f"Comparing {forecast_horizon}-month impact of different intervention strategies"
            )
        except Exception as e:
            warning_message(f"Could not generate strategy chart: {str(e)}")
    else:
        info_message(
            "Strategy scenarios require 'churn' column from historical data. "
            "This analysis shows how different intervention strategies could reduce churn over time."
        )
    
    vertical_space()
    divider()
    
    # ========== EXPORT & DOWNLOAD ==========
    section_header("Export & Download", "Download predictions and data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Prediction Results**")
        if st.button("Download Predictions CSV", key='dl_pred'):
            # Select relevant prediction columns
            prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
            pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
            
            export_cols = ['id_user', pred_col, prob_col]
            
            # Add neural network columns if available
            if 'nn_prediction' in df.columns:
                export_cols.extend(['nn_prediction', 'nn_probability'])
            
            # Add some context columns
            context_cols = ['state', 'usertype', 'share_tier', 'total_amount', 'total_trx']
            for col in context_cols:
                if col in df.columns:
                    export_cols.append(col)
            
            csv = df[export_cols].to_csv(index=False)
            st.download_button(
                "Click to Download",
                csv,
                "churn_predictions.csv",
                "text/csv",
                key='dl_btn'
            )
            success_message("Prediction data ready for download")
    
    with col2:
        st.markdown("**Full Dataset**")
        if st.button("Download Full Data CSV", key='dl_full'):
            csv = df.to_csv(index=False)
            st.download_button(
                "Click to Download",
                csv,
                "full_data_with_predictions.csv",
                "text/csv",
                key='dl_full_btn'
            )
            success_message("Full dataset ready for download")
    
    with col3:
        st.markdown("**Summary Statistics**")
        if st.button("View Summary Stats", key='view_stats'):
            st.markdown("---")
            st.markdown("**Dataset Summary:**")
            
            # Basic stats
            st.write(f"- Total Users: {len(df):,}")
            
            if 'xgb_probability' in df.columns or 'churn_probability' in df.columns:
                prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
                pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
                
                at_risk = df[pred_col].sum()
                avg_risk = df[prob_col].mean() * 100
                
                st.write(f"- At-Risk Users: {at_risk:,} ({at_risk/len(df)*100:.1f}%)")
                st.write(f"- Average Risk Score: {avg_risk:.2f}%")
            
            if 'state' in df.columns:
                st.write(f"- States Covered: {df['state'].nunique()}")
            
            if 'total_amount' in df.columns:
                st.write(f"- Total Transaction Amount: ${df['total_amount'].sum():,.2f}")


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main Streamlit application entry point."""
    
    # ========== PAGE CONFIGURATION ==========
    st.set_page_config(
        page_title="Churn Risk Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Apply custom styling
    apply_dashboard_css()
    
    # Initialize session state
    initialize_session_state()
    
    # ========== SIDEBAR ==========
    sidebar_title()
    current_page = sidebar_page_navigation()
    filters = sidebar_filters()
    sidebar_info()
    
    # ========== DATA LOADING SECTION ==========
    st.sidebar.markdown("---")
    uploaded_file = file_uploader_section()
    
    # Determine data path
    if uploaded_file:
        # Save uploaded file temporarily
        temp_path = Path("temp_uploaded_data.csv")
        try:
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            data_path = str(temp_path)
            st.sidebar.success(f"Using uploaded file: {uploaded_file.name}")
        except Exception as e:
            st.sidebar.error(f"Error saving uploaded file: {str(e)}")
            data_path = "ReferenceFiles/pase_integrada (3).csv"
    else:
        data_path = "ReferenceFiles/pase_integrada (3).csv"
    
    # Load data with spinner
    with loading_spinner("Loading data and running predictions..."):
        # Load and predict
        df, error = load_and_predict_data(data_path, filters['model'])
        
        if error:
            error_message(f"Error: {error}")
            st.stop()
        
        if df is None:
            error_message("Failed to load data")
            st.stop()
        
        # Success message - subtle but visible
        st.markdown(
            f"<p style='color: #000000; font-size: 0.875rem; margin-bottom: 0.25rem;'>✓ Data loaded: {len(df):,} users analyzed</p>",
            unsafe_allow_html=True
        )
        
        # Load transaction data (optional, for trends)
        transaction_df = None
        trans_error = None
        
        try:
            transaction_df, trans_error = load_transaction_data_safe(
                "ReferenceFiles/combined_transactions (1).csv"
            )
            if trans_error:
                st.sidebar.warning(trans_error)
        except:
            pass  # Silently skip if transaction data not available
    
    # ========== PAGE ROUTING ==========
    # Route to the appropriate page based on navigation selection
    
    if current_page == "Overview & KPIs":
        render_page_overview(df, transaction_df)
        
    elif current_page == "Risk Analysis":
        render_page_risk_analysis(df)
        
    elif current_page == "Predictions & Scenarios":
        render_page_predictions(df)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()

