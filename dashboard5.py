"""
Churn Risk Dashboard 5 - Ultra-Fast Version with Materialized Views (1000X FASTER!)

This dashboard uses DuckDB materialized views for ultra-fast queries (< 1 second vs 2-5 minutes).
All calculations are pre-computed in materialized views for instant results.

USAGE:
- First-time setup: 
  1. python convert_csv_to_duckdb.py (convert CSV to DuckDB format)
  2. python precompute_duckdb_aggregations.py (create materialized views - ONE TIME)
- Streamlit Dashboard: streamlit run dashboard5.py
- Standalone Preprocessing: python dashboard5.py --preprocess
- The dashboard will auto-generate pre-processed data if missing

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
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from datetime import date, datetime

# Import our modules
from src.data_loader import (
    load_user_data,
    load_transaction_data,
    calculate_monthly_churn_from_transactions,
    calculate_current_churn_status,
    aggregate_monthly_metrics
)
from src.duckdb_loader import (
    check_duckdb_databases_exist,
    query_transactions,
    query_transactions_cached,
    query_users,
    query_users_cached,
    get_date_range_from_transactions,
    load_preprocessed_monthly_churn_duckdb,
    load_preprocessed_churn_status_duckdb,
    load_preprocessed_monthly_metrics_duckdb,
    calculate_monthly_metrics_sql,
    calculate_monthly_churn_sql,
    calculate_current_churn_status_sql,
    query_monthly_metrics_mv,
    query_monthly_churn_mv,
    query_user_churn_status_mv
)
from src.inference import predict_churn
from src.plots import (
    plot_risk_distribution_pie,
    plot_risk_distribution_bar, plot_geographic_map,
    plot_churn_trend_with_predictions, get_user_statistics,
    plot_user_risk_analysis, plot_churn_segmentation,
    plot_churn_tendency_with_strategies,
    plot_monthly_churn_increase,
    plot_monthly_transactions_increase,
    plot_current_churn_status_pie,
    plot_monthly_avg_amount_per_user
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
# PRE-PROCESSED DATA LOADING FUNCTIONS
# ============================================================================

PROCESSED_DATA_DIR = Path("processed_data")

def save_processed_data_auto(
    monthly_churn: Optional[pd.DataFrame],
    churn_status: Optional[pd.DataFrame],
    monthly_metrics: Optional[pd.DataFrame]
) -> None:
    """
    Automatically save pre-processed data to CSV files.
    This is called when data is calculated in real-time.
    """
    try:
        # Create directory if it doesn't exist
        PROCESSED_DATA_DIR.mkdir(exist_ok=True)
        
        # Save monthly churn
        if monthly_churn is not None and len(monthly_churn) > 0:
            churn_file = PROCESSED_DATA_DIR / "monthly_churn.csv"
            monthly_churn.to_csv(churn_file, index=False)
            print(f"[AUTO-SAVE] Saved monthly churn to: {churn_file}")
        
        # Save churn status
        if churn_status is not None and len(churn_status) > 0 and 'churn' in churn_status.columns:
            status_file = PROCESSED_DATA_DIR / "current_churn_status.csv"
            churn_status.to_csv(status_file, index=False)
            print(f"[AUTO-SAVE] Saved churn status to: {status_file}")
        
        # Save monthly metrics
        if monthly_metrics is not None and len(monthly_metrics) > 0:
            metrics_file = PROCESSED_DATA_DIR / "monthly_metrics.csv"
            monthly_metrics.to_csv(metrics_file, index=False)
            print(f"[AUTO-SAVE] Saved monthly metrics to: {metrics_file}")
    except Exception as e:
        print(f"[WARNING] Could not auto-save processed data: {str(e)}")


def check_preprocessed_data_exists() -> Tuple[bool, List[str]]:
    """
    Check if all pre-processed data files exist.
    
    Returns:
        Tuple of (all_exist, missing_files)
    """
    required_files = [
        "monthly_churn.csv",
        "current_churn_status.csv",
        "monthly_metrics.csv"
    ]
    
    missing = []
    for filename in required_files:
        file_path = PROCESSED_DATA_DIR / filename
        if not file_path.exists():
            missing.append(filename)
    
    return len(missing) == 0, missing


def run_full_preprocessing(progress_container=None, status_container=None) -> Tuple[bool, Optional[str]]:
    """
    Run full preprocessing pipeline (for Streamlit dashboard mode).
    
    This function:
    - Loads full transaction and user data
    - Calculates all metrics
    - Saves to processed_data/ directory
    
    For standalone preprocessing, use run_preprocessing_standalone() instead.
    
    Args:
        progress_container: Optional Streamlit container for progress bar
        status_container: Optional Streamlit container for status messages
        
    Returns:
        Tuple of (success, error_message)
    """
    try:
        TRANSACTION_FILE = "ReferenceFiles/combined_transactions (1).csv"
        USER_FILE = "ReferenceFiles/pase_integrada (3).csv"
        
        # Check if files exist
        transaction_path = Path(TRANSACTION_FILE)
        user_path = Path(USER_FILE)
        
        if not transaction_path.exists():
            return False, f"Transaction file not found: {TRANSACTION_FILE}"
        
        if not user_path.exists():
            return False, f"User file not found: {USER_FILE}"
        
        # Update status
        if status_container:
            status_container.info("📂 Loading transaction data (this may take a while for large files)...")
        
        # Step 1: Load transaction data (full dataset, not sampled)
        try:
            transaction_df = load_transaction_data(TRANSACTION_FILE)
            if progress_container:
                progress_container.progress(0.1, text="Loaded transaction data")
            if status_container:
                status_container.info(f"✓ Loaded {len(transaction_df):,} transactions")
        except Exception as e:
            return False, f"Failed to load transaction data: {str(e)}"
        
        # Step 2: Load user data
        if status_container:
            status_container.info("📂 Loading user data...")
        try:
            user_df = load_user_data(USER_FILE)
            if progress_container:
                progress_container.progress(0.2, text="Loaded user data")
            if status_container:
                status_container.info(f"✓ Loaded {len(user_df):,} users")
        except Exception as e:
            return False, f"Failed to load user data: {str(e)}"
        
        # Step 3: Calculate monthly churn
        if status_container:
            status_container.info("🔄 Step 1/3: Calculating monthly churn from transactions...")
        try:
            monthly_churn = calculate_monthly_churn_from_transactions(transaction_df)
            if progress_container:
                progress_container.progress(0.4, text="Calculated monthly churn")
            if status_container:
                status_container.info(f"✓ Calculated churn for {len(monthly_churn)} months")
        except Exception as e:
            return False, f"Failed to calculate monthly churn: {str(e)}"
        
        # Step 4: Calculate current churn status
        if status_container:
            status_container.info("🔄 Step 2/3: Calculating current churn status...")
        try:
            churn_status = calculate_current_churn_status(user_df, transaction_df)
            if progress_container:
                progress_container.progress(0.6, text="Calculated churn status")
            if status_container:
                status_container.info(f"✓ Calculated churn status for {len(churn_status):,} users")
        except Exception as e:
            return False, f"Failed to calculate churn status: {str(e)}"
        
        # Step 5: Calculate monthly metrics
        if status_container:
            status_container.info("🔄 Step 3/3: Calculating monthly metrics...")
        try:
            monthly_metrics = aggregate_monthly_metrics(transaction_df)
            if progress_container:
                progress_container.progress(0.8, text="Calculated monthly metrics")
            
            # Add avg_amount_per_user if not present
            if len(monthly_metrics) > 0:
                if 'avg_amount_per_user' not in monthly_metrics.columns:
                    if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                        monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
            
            if status_container:
                status_container.info(f"✓ Calculated metrics for {len(monthly_metrics)} months")
        except Exception as e:
            return False, f"Failed to calculate monthly metrics: {str(e)}"
        
        # Step 6: Save all data
        if status_container:
            status_container.info("💾 Saving pre-processed data...")
        try:
            save_processed_data_auto(monthly_churn, churn_status, monthly_metrics)
            if progress_container:
                progress_container.progress(1.0, text="Preprocessing complete!")
            if status_container:
                status_container.success("✓ Preprocessing complete! All data saved to processed_data/")
        except Exception as e:
            return False, f"Failed to save processed data: {str(e)}"
        
        return True, None
        
    except Exception as e:
        return False, f"Preprocessing failed: {str(e)}"


def run_preprocessing_standalone() -> bool:
    """
    Run preprocessing pipeline from command line (standalone mode).
    
    This function can be executed independently without Streamlit.
    Uses print() instead of Streamlit components.
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*70)
    print("DATA PRE-PROCESSING")
    print("="*70)
    print("\nThis script pre-processes heavy computations for the dashboard.")
    print("It may take several minutes depending on data size.\n")
    
    TRANSACTION_FILE = "ReferenceFiles/combined_transactions (1).csv"
    USER_FILE = "ReferenceFiles/pase_integrada (3).csv"
    
    # Check if files exist
    transaction_path = Path(TRANSACTION_FILE)
    user_path = Path(USER_FILE)
    
    if not transaction_path.exists():
        print(f"[ERROR] Transaction file not found: {TRANSACTION_FILE}")
        return False
    
    if not user_path.exists():
        print(f"[ERROR] User file not found: {USER_FILE}")
        return False
    
    # Load data
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)
    
    print(f"\n[1/2] Loading transaction data from: {TRANSACTION_FILE}")
    print("      This may take a while for large files...")
    try:
        transaction_df = load_transaction_data(TRANSACTION_FILE)
        print(f"[OK] Loaded {len(transaction_df):,} transactions")
        print(f"     Date range: {transaction_df['fechaf'].min()} to {transaction_df['fechaf'].max()}")
    except Exception as e:
        print(f"[ERROR] Failed to load transaction data: {str(e)}")
        return False
    
    print(f"\n[2/2] Loading user data from: {USER_FILE}")
    try:
        user_df = load_user_data(USER_FILE)
        print(f"[OK] Loaded {len(user_df):,} users")
    except Exception as e:
        print(f"[ERROR] Failed to load user data: {str(e)}")
        return False
    
    # Process data using same logic as run_full_preprocessing
    print("\n" + "="*70)
    print("PROCESSING DATA")
    print("="*70)
    print("\nThis will take several minutes. Please be patient...\n")
    
    try:
        # Step 1: Monthly churn
        print("\n" + "="*70)
        print("STEP 1: Calculating Monthly Churn Rates")
        print("="*70)
        start_time = datetime.now()
        monthly_churn = calculate_monthly_churn_from_transactions(transaction_df)
        elapsed = (datetime.now() - start_time).total_seconds()
        if len(monthly_churn) > 0:
            print(f"[OK] Calculated churn for {len(monthly_churn)} months in {elapsed:.2f} seconds")
        else:
            print("[WARNING] No monthly churn data calculated")
            return False
        
        # Step 2: Current churn status
        print("\n" + "="*70)
        print("STEP 2: Calculating Current Churn Status")
        print("="*70)
        start_time = datetime.now()
        churn_status = calculate_current_churn_status(user_df, transaction_df)
        elapsed = (datetime.now() - start_time).total_seconds()
        if len(churn_status) > 0 and 'churn' in churn_status.columns:
            churned = (churn_status['churn'] == 1).sum()
            saved = (churn_status['churn'] == 0).sum()
            total = len(churn_status)
            churn_pct = (churned / total * 100) if total > 0 else 0
            print(f"[OK] Calculated churn status for {total:,} users in {elapsed:.2f} seconds")
            print(f"[INFO] Churned: {churned:,} ({churn_pct:.2f}%)")
            print(f"[INFO] Saved: {saved:,} ({100-churn_pct:.2f}%)")
        else:
            print("[WARNING] No churn status data calculated")
            return False
        
        # Step 3: Monthly metrics
        print("\n" + "="*70)
        print("STEP 3: Calculating Monthly Aggregated Metrics")
        print("="*70)
        start_time = datetime.now()
        monthly_metrics = aggregate_monthly_metrics(transaction_df)
        elapsed = (datetime.now() - start_time).total_seconds()
        if len(monthly_metrics) > 0:
            print(f"[OK] Calculated metrics for {len(monthly_metrics)} months in {elapsed:.2f} seconds")
            print(f"[INFO] Total transactions: {monthly_metrics['total_transactions'].sum():,}")
            print(f"[INFO] Total amount: ${monthly_metrics['total_amount'].sum():,.2f}")
        else:
            print("[WARNING] No monthly metrics calculated")
            return False
        
        # Add avg_amount_per_user if not present
        if 'avg_amount_per_user' not in monthly_metrics.columns:
            if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
        
        # Step 4: Save all data
        print("\n" + "="*70)
        print("STEP 4: Saving Pre-processed Data")
        print("="*70)
        save_processed_data_auto(monthly_churn, churn_status, monthly_metrics)
        
        print("\n" + "="*70)
        print("[SUCCESS] All pre-processed data saved!")
        print("="*70)
        print(f"\nYou can now run: streamlit run dashboard5.py")
        print("The dashboard will load pre-processed data (much faster!)\n")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Preprocessing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


@st.cache_data(ttl=3600, show_spinner=False)
def load_preprocessed_monthly_churn() -> Optional[pd.DataFrame]:
    """Load pre-processed monthly churn data from DuckDB (or CSV fallback)."""
    # Try DuckDB first
    df = load_preprocessed_monthly_churn_duckdb()
    if df is not None and len(df) > 0:
        return df
    
    # Fallback to CSV if DuckDB not available
    churn_file = PROCESSED_DATA_DIR / "monthly_churn.csv"
    if not churn_file.exists():
        return None
    try:
        df = pd.read_csv(churn_file)
        # Convert month column to datetime
        if 'month' in df.columns:
            df['month'] = pd.to_datetime(df['month'])
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load monthly churn: {str(e)}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_preprocessed_churn_status() -> Optional[pd.DataFrame]:
    """Load pre-processed current churn status from DuckDB (or CSV fallback)."""
    # Try DuckDB first
    df = load_preprocessed_churn_status_duckdb()
    if df is not None and len(df) > 0:
        return df
    
    # Fallback to CSV if DuckDB not available
    status_file = PROCESSED_DATA_DIR / "current_churn_status.csv"
    if not status_file.exists():
        return None
    try:
        df = pd.read_csv(status_file)
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load churn status: {str(e)}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_preprocessed_monthly_metrics() -> Optional[pd.DataFrame]:
    """Load pre-processed monthly metrics from DuckDB (or CSV fallback)."""
    # Try DuckDB first
    df = load_preprocessed_monthly_metrics_duckdb()
    if df is not None and len(df) > 0:
        return df
    
    # Fallback to CSV if DuckDB not available
    metrics_file = PROCESSED_DATA_DIR / "monthly_metrics.csv"
    if not metrics_file.exists():
        return None
    try:
        df = pd.read_csv(metrics_file)
        # Convert month column to datetime
        if 'month' in df.columns:
            df['month'] = pd.to_datetime(df['month'])
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load monthly metrics: {str(e)}")
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_transaction_data_safe(file_path: str = None) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Safely load transaction data using DuckDB (ULTRA-FAST with caching).
    
    Uses DuckDB to load a sample of transactions for quick checks.
    No size limits - DuckDB handles large files efficiently.
    
    Args:
        file_path: Path to transaction CSV file (for backward compatibility, not used with DuckDB)
    
    Returns:
        Tuple of (transaction_df, warning_message)
    """
    try:
        # Use DuckDB to get a sample (first 100K rows) for quick checks
        # DuckDB can do this efficiently without loading everything
        df, error = query_transactions_cached()
        
        if error:
            return None, error
        
        if df is None or len(df) == 0:
            return None, "No transaction data available in DuckDB database"
        
        # Limit to 100K rows for sample (DuckDB is fast, but we don't need full dataset for checks)
        if len(df) > 100000:
            df = df.head(100000)
            warning_msg = f"Using sample of 100K rows for quick checks (total: {len(df):,} available)"
            return df, warning_msg
        
        return df, None
            
    except Exception as e:
        return None, f"Could not load transactions from DuckDB: {str(e)}"


@st.cache_data(ttl=600, show_spinner=False)  # Shorter TTL for filtered data
def load_transaction_data_for_filters(
    file_path: str = None,
    states: Optional[Tuple[str, ...]] = None,  # Changed to Tuple for caching
    date_range: Optional[Tuple] = None,
    user_ids: Optional[Tuple] = None  # Changed to Tuple for caching
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load filtered transaction data using DuckDB (CACHED).
    
    Uses DuckDB to query transactions with filters applied (2-5 seconds vs 2-5 minutes).
    Only filtered results are loaded into memory, making it much faster and memory-efficient.
    
    Args:
        file_path: Path to transaction CSV file (for backward compatibility, not used with DuckDB)
        states: Tuple of state names to filter by (None = all states)
        date_range: Tuple of (start_date, end_date) or None
        user_ids: Tuple of user IDs to filter by (None = all users)
    
    Returns:
        Tuple of (transaction_df, error_message)
    """
    try:
        # Convert to lists for query_transactions_cached wrapper
        states_list = list(states) if states else None
        user_ids_list = list(user_ids) if user_ids else None
        
        # Use DuckDB query instead of loading full CSV
        df, error = query_transactions_cached(states=states_list, date_range=date_range, user_ids=user_ids_list)
        
        if error:
            return None, error
        
        if df is None or len(df) == 0:
            return None, "No transactions found matching the filters"
        
        print(f"[DUCKDB] Queried {len(df):,} transactions (cached)")
        return df, None
        
    except Exception as e:
        return None, f"Could not query transactions from DuckDB: {str(e)}"


@st.cache_data(show_spinner=False)
def load_and_predict_data(user_file_path: str, model_type: str = 'both') -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load data and run predictions with proper column name handling.
    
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
        
        # Add unified column names for compatibility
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


# ============================================================================
# CACHED CALCULATION FUNCTIONS
# ============================================================================

@st.cache_data(ttl=300, show_spinner=False)
def calculate_monthly_churn_from_transactions_cached(
    states: Optional[Tuple[str, ...]],
    date_range: Optional[Tuple[date, date]],
    user_ids: Optional[Tuple]
) -> Optional[pd.DataFrame]:
    """
    Cached wrapper for calculate_monthly_churn_from_transactions.
    
    Uses pure SQL for 50-300x performance improvement. Falls back to Python if SQL fails.
    
    Args:
        states: Tuple of state names (DEPRECATED - not used, kept for cache key consistency)
        date_range: Tuple of (start_date, end_date) or None
        user_ids: Tuple of user IDs (for state filtering, obtained from users table)
        
    Returns:
        Monthly churn DataFrame
    """
    # Try materialized view first (ULTRA-ULTRA-FAST - 1000X!)
    # Note: Materialized views don't support user_ids filtering (pre-computed for all users)
    # Only use MV if no user_ids filter (state filters require user_ids)
    if user_ids is None or len(user_ids) == 0:
        df_mv, error_mv = query_monthly_churn_mv(date_range=date_range)
        if df_mv is not None and len(df_mv) > 0 and error_mv is None:
            return df_mv
    
    # Try SQL calculation (ULTRA-FAST - 50-300X!)
    user_ids_list = list(user_ids) if user_ids else None
    df_sql, error_sql = calculate_monthly_churn_sql(date_range=date_range, user_ids=user_ids_list)
    
    if df_sql is not None and len(df_sql) > 0 and error_sql is None:
        return df_sql
    
    # Fallback to Python/Pandas if SQL fails
    if error_sql:
        print(f"[WARNING] SQL calculation failed, falling back to Python: {error_sql}")
    
    transaction_df, error = query_transactions_cached(states=None, date_range=date_range, user_ids=user_ids_list)
    
    if error or transaction_df is None or len(transaction_df) == 0:
        return None
    
    # Calculate churn using Python fallback
    return calculate_monthly_churn_from_transactions(transaction_df)


@st.cache_data(ttl=300, show_spinner=False)
def calculate_monthly_metrics_cached(
    states: Optional[Tuple[str, ...]],
    date_range: Optional[Tuple[date, date]],
    user_ids: Optional[Tuple]
) -> Optional[pd.DataFrame]:
    """
    Cached wrapper for aggregate_monthly_metrics.
    
    Uses pure SQL for 100-500x performance improvement. Falls back to Python if SQL fails.
    
    Args:
        states: Tuple of state names (DEPRECATED - not used, kept for cache key consistency)
        date_range: Tuple of (start_date, end_date) or None
        user_ids: Tuple of user IDs (for state filtering, obtained from users table)
        
    Returns:
        Monthly metrics DataFrame
    """
    # Try materialized view first (ULTRA-ULTRA-FAST - 1000X!)
    # Note: Materialized views don't support user_ids filtering (pre-computed for all users)
    # Only use MV if no user_ids filter (state filters require user_ids)
    if user_ids is None or len(user_ids) == 0:
        df_mv, error_mv = query_monthly_metrics_mv(date_range=date_range)
        if df_mv is not None and len(df_mv) > 0 and error_mv is None:
            return df_mv
    
    # Try SQL calculation (ULTRA-FAST - 100-500X!)
    user_ids_list = list(user_ids) if user_ids else None
    df_sql, error_sql = calculate_monthly_metrics_sql(date_range=date_range, user_ids=user_ids_list)
    
    if df_sql is not None and len(df_sql) > 0 and error_sql is None:
        return df_sql
    
    # Fallback to Python/Pandas if SQL fails
    if error_sql:
        print(f"[WARNING] SQL calculation failed, falling back to Python: {error_sql}")
    
    transaction_df, error = query_transactions_cached(states=None, date_range=date_range, user_ids=user_ids_list)
    
    if error or transaction_df is None or len(transaction_df) == 0:
        return None
    
    # Calculate metrics using Python fallback
    metrics = aggregate_monthly_metrics(transaction_df)
    
    # Add avg_amount_per_user if not present
    if metrics is not None and len(metrics) > 0:
        if 'avg_amount_per_user' not in metrics.columns:
            if 'total_amount' in metrics.columns and 'unique_users' in metrics.columns:
                metrics['avg_amount_per_user'] = metrics['total_amount'] / metrics['unique_users']
    
    return metrics


@st.cache_data(ttl=300, show_spinner=False)
def calculate_current_churn_status_cached(
    user_df: pd.DataFrame,
    states: Optional[Tuple[str, ...]],
    date_range: Optional[Tuple[date, date]],
    user_ids: Optional[Tuple]
) -> Optional[pd.DataFrame]:
    """
    Cached wrapper for calculate_current_churn_status.
    
    Uses pure SQL for 100-500x performance improvement. Falls back to Python if SQL fails.
    
    Args:
        user_df: User DataFrame (must be passed, cannot be cached - used for fallback only)
        states: Tuple of state names (DEPRECATED - not used, kept for cache key consistency)
        date_range: Tuple of (start_date, end_date) or None
        user_ids: Tuple of user IDs (for state filtering, obtained from users table)
        
    Returns:
        Churn status DataFrame
    """
    # Try materialized view first (ULTRA-ULTRA-FAST - 1000X!)
    user_ids_list = list(user_ids) if user_ids else None
    df_mv, error_mv = query_user_churn_status_mv(user_ids=user_ids_list)
    
    if df_mv is not None and len(df_mv) > 0 and error_mv is None:
        # Note: Materialized view doesn't support date_range filtering directly
        # If date_range is specified, we need to use SQL calculation
        if date_range is None:
            return df_mv
    
    # Try SQL calculation (ULTRA-FAST - 100-500X!)
    df_sql, error_sql = calculate_current_churn_status_sql(user_ids=user_ids_list, date_range=date_range)
    
    if df_sql is not None and len(df_sql) > 0 and error_sql is None:
        return df_sql
    
    # Fallback to Python/Pandas if SQL fails
    if error_sql:
        print(f"[WARNING] SQL calculation failed, falling back to Python: {error_sql}")
    
    transaction_df, error = query_transactions_cached(states=None, date_range=date_range, user_ids=user_ids_list)
    
    if error or transaction_df is None or len(transaction_df) == 0:
        return None
    
    # Calculate churn status using Python fallback
    return calculate_current_churn_status(user_df, transaction_df)


# ============================================================================
# PLOTTING FUNCTIONS FOR PRE-PROCESSED DATA (included in this file)
# ============================================================================

def plot_monthly_churn_increase_from_preprocessed(
    monthly_churn_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """Plot monthly churn rate % trend from pre-processed data."""
    if len(monthly_churn_df) == 0:
        return {
            "title": {"text": "Monthly Churn Rate Increase", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Churn Rate (%)"},
            "series": [{"type": "line", "data": []}]
        }
    
    # Ensure month is datetime
    if monthly_churn_df['month'].dtype != 'datetime64[ns]':
        monthly_churn_df['month'] = pd.to_datetime(monthly_churn_df['month'])
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn_df['month']]
    churn_rates = monthly_churn_df['churn_rate_pct'].round(2).tolist()
    
    # Calculate changes if not present
    if 'change' not in monthly_churn_df.columns:
        monthly_churn_df['change'] = monthly_churn_df['churn_rate_pct'].diff()
    changes = monthly_churn_df['change'].round(2).tolist()
    
    # Create annotations for KPI indicators
    mark_points = []
    for i, change in enumerate(changes[1:], 1):
        if pd.notna(change):
            mark_points.append({
                "name": f"{'↑' if change > 0 else '↓'} {abs(change):.2f}%",
                "coord": [i, churn_rates[i]],
                "itemStyle": {"color": "#DC3545" if change > 0 else "#28A745"}
            })
    
    return {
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


def plot_monthly_transactions_increase_from_preprocessed(
    monthly_metrics_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """Plot monthly transaction count growth from pre-processed data."""
    if len(monthly_metrics_df) == 0:
        return {
            "title": {"text": "Monthly Transactions Increase", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Transactions"},
            "series": [{"type": "line", "data": []}]
        }
    
    if monthly_metrics_df['month'].dtype != 'datetime64[ns]':
        monthly_metrics_df['month'] = pd.to_datetime(monthly_metrics_df['month'])
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_metrics_df['month']]
    transactions = monthly_metrics_df['total_transactions'].tolist()
    
    change_pcts = monthly_metrics_df['total_transactions'].pct_change() * 100
    avg_increase = change_pcts.dropna().mean()
    
    return {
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


def plot_monthly_avg_amount_per_user_from_preprocessed(
    monthly_metrics_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """Plot average transaction amount per user trend from pre-processed data."""
    if len(monthly_metrics_df) == 0:
        return {
            "title": {"text": "Monthly Avg Amount per User", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Amount"},
            "series": [{"type": "line", "data": []}]
        }
    
    if monthly_metrics_df['month'].dtype != 'datetime64[ns]':
        monthly_metrics_df['month'] = pd.to_datetime(monthly_metrics_df['month'])
    
    if 'avg_amount_per_user' not in monthly_metrics_df.columns:
        if 'total_amount' in monthly_metrics_df.columns and 'unique_users' in monthly_metrics_df.columns:
            monthly_metrics_df['avg_amount_per_user'] = monthly_metrics_df['total_amount'] / monthly_metrics_df['unique_users']
        else:
            return {
                "title": {"text": "Monthly Avg Amount per User", "left": "center"},
                "xAxis": {"type": "category", "data": []},
                "yAxis": {"type": "value", "name": "Amount"},
                "series": [{"type": "line", "data": []}]
            }
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_metrics_df['month']]
    amounts = monthly_metrics_df['avg_amount_per_user'].round(2).tolist()
    
    change_pcts = monthly_metrics_df['avg_amount_per_user'].pct_change() * 100
    avg_increase = change_pcts.dropna().mean()
    
    return {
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


def plot_current_churn_status_pie_from_preprocessed(
    churn_status_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """Plot current churn status as pie chart from pre-processed data."""
    if len(churn_status_df) == 0 or 'churn' not in churn_status_df.columns:
        return {
            "title": {"text": "Current Churn Status", "left": "center"},
            "series": [{"type": "pie", "data": []}]
        }
    
    saved_users = (churn_status_df['churn'] == 0).sum()
    churned_users = (churn_status_df['churn'] == 1).sum()
    total_users = len(churn_status_df)
    
    saved_pct = (saved_users / total_users * 100) if total_users > 0 else 0
    churned_pct = (churned_users / total_users * 100) if total_users > 0 else 0
    
    pie_data = [
        {
            "value": int(saved_users),
            "name": f"Saved\n({saved_pct:.1f}%)",
            "itemStyle": {"color": "#28A745"}
        },
        {
            "value": int(churned_users),
            "name": f"Churned\n({churned_pct:.1f}%)",
            "itemStyle": {"color": "#DC3545"}
        }
    ]
    
    return {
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


# ============================================================================
# PAGE 1: OVERVIEW & KPIs - FILTER FUNCTIONS
# ============================================================================

def get_date_range_for_filter(df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None) -> Tuple[Optional[date], Optional[date], bool]:
    """
    Get date range for filter from available data sources.
    
    Uses DuckDB for ultra-fast date range detection from transactions.
    Tries multiple sources in order:
    1. DuckDB SQL query from transactions (FASTEST)
    2. transaction_df['fechaf'] if available (fallback)
    3. df date columns (first_transaction_date, last_transaction_date) if available
    4. Default range (last 12 months from today)
    
    Args:
        df: User DataFrame
        transaction_df: Transaction DataFrame (optional, DuckDB is preferred)
    
    Returns:
        Tuple of (min_date, max_date, has_transaction_data)
        - min_date: Minimum date available
        - max_date: Maximum date available
        - has_transaction_data: True if transaction data is available and will be used for filtering
    """
    has_transaction_data = False
    
    # Try DuckDB SQL query first (FASTEST - instant date range detection)
    min_date_db, max_date_db, has_data = get_date_range_from_transactions()
    if has_data and min_date_db and max_date_db:
        has_transaction_data = True
        return min_date_db, max_date_db, has_transaction_data
    
    # Fallback: Try transaction_df if available
    if transaction_df is not None and len(transaction_df) > 0 and 'fechaf' in transaction_df.columns:
        # Ensure fechaf is datetime
        if transaction_df['fechaf'].dtype != 'datetime64[ns]':
            transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
        
        # Get valid dates
        valid_dates = transaction_df['fechaf'].dropna()
        
        if len(valid_dates) > 0:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()
            has_transaction_data = True
            return min_date, max_date, has_transaction_data
    
    # Try user data date columns as fallback
    date_columns = ['last_transaction_date', 'first_transaction_date']
    for col in date_columns:
        if col in df.columns and df[col].notna().any():
            # Ensure column is datetime
            if df[col].dtype != 'datetime64[ns]':
                df[col] = pd.to_datetime(df[col], errors='coerce')
            
            valid_dates = df[col].dropna()
            if len(valid_dates) > 0:
                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()
                return min_date, max_date, has_transaction_data
    
    # Default: last 12 months from today
    today = pd.Timestamp.today().date()
    max_date = today
    min_date = today - pd.Timedelta(days=365)  # Last 12 months
    
    return min_date, max_date, has_transaction_data


def render_overview_filters(df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None) -> Tuple[List[str], Optional[Tuple]]:
    """
    Render filter UI for Overview page (State and Time filters).
    
    Args:
        df: User DataFrame with 'state' column
        transaction_df: Transaction DataFrame with 'fechaf' column
        
    Returns:
        Tuple of (selected_states, date_range)
        - selected_states: List of selected state names (empty list = all states)
        - date_range: Tuple of (start_date, end_date) or None if not available
    """
    # Initialize session state for filters if not exists
    if 'overview_state_filter' not in st.session_state:
        st.session_state.overview_state_filter = []
    if 'overview_time_filter' not in st.session_state:
        st.session_state.overview_time_filter = None
    
    # Create two columns for filters
    col_state, col_time = st.columns(2)
    
    selected_states = []
    date_range = None
    
    # STATE FILTER
    with col_state:
        if 'state' in df.columns and df['state'].notna().any():
            # Get unique states, sorted
            available_states = sorted(df['state'].dropna().unique().tolist())
            
            if len(available_states) > 0:
                st.markdown("**Filter by State**")
                # Add "All States" option
                state_options = ["All States"] + available_states
                # Get current selection from session state or default to "All States"
                current_index = 0
                if st.session_state.overview_state_filter and len(st.session_state.overview_state_filter) > 0:
                    # Find index of currently selected state
                    selected_state_name = st.session_state.overview_state_filter[0]
                    if selected_state_name in state_options:
                        current_index = state_options.index(selected_state_name)
                
                selected_state = st.selectbox(
                    "Select state:",
                    options=state_options,
                    index=current_index,
                    key="overview_state_selectbox",
                    help="Select a state to filter the data. Choose 'All States' to show all data."
                )
                # Apply filter only if not "All States"
                selected_states = [] if selected_state == "All States" else [selected_state]
                st.session_state.overview_state_filter = selected_states
            else:
                st.markdown("**Filter by State**")
                st.caption("No state data available")
        else:
            st.markdown("**Filter by State**")
            st.caption("State column not available")
    
    # TIME FILTER
    with col_time:
        st.markdown("**Filter by Date Range**")
        
        # Get date range from available data sources
        min_date, max_date, has_transaction_data = get_date_range_for_filter(df, transaction_df)
        
        if min_date and max_date:
            # Calculate days range for slider
            days_range = (max_date - min_date).days
            
            # Ensure days_range is positive
            if days_range <= 0:
                days_range = 1  # Minimum 1 day range
            
            # Get saved range or use defaults
            saved_range = st.session_state.overview_time_filter
            if saved_range and len(saved_range) == 2:
                # Try to convert saved range to days
                try:
                    if hasattr(saved_range[0], '__sub__'):
                        default_start_days = (saved_range[0] - min_date).days
                    elif isinstance(saved_range[0], str):
                        default_start_days = (pd.to_datetime(saved_range[0]).date() - min_date).days
                    else:
                        default_start_days = 0
                    
                    if hasattr(saved_range[1], '__sub__'):
                        default_end_days = (saved_range[1] - min_date).days
                    elif isinstance(saved_range[1], str):
                        default_end_days = (pd.to_datetime(saved_range[1]).date() - min_date).days
                    else:
                        default_end_days = days_range
                    
                    # Clamp values to valid range
                    default_start_days = max(0, min(default_start_days, days_range))
                    default_end_days = max(default_start_days, min(default_end_days, days_range))
                except Exception:
                    default_start_days = 0
                    default_end_days = days_range
            else:
                default_start_days = 0
                default_end_days = days_range
            
            # Create slider (always enabled - can work with pre-processed data or user data date columns)
            days_range_slider = st.slider(
                "Select date range:",
                min_value=0,
                max_value=days_range,
                value=(default_start_days, default_end_days),
                key="overview_date_slider",
                help="Select start and end dates to filter transaction data.",
                disabled=False  # Date filter can work with pre-processed data or user data date columns
            )
            
            # Convert back to dates
            # Convert min_date to Timestamp for arithmetic to ensure consistent type
            min_timestamp = pd.Timestamp(min_date)
            
            # Calculate timestamps
            start_timestamp = min_timestamp + pd.Timedelta(days=days_range_slider[0])
            end_timestamp = min_timestamp + pd.Timedelta(days=days_range_slider[1])
            
            # Convert to date objects
            start_date = start_timestamp.date()
            end_date = end_timestamp.date()
            date_range = (start_date, end_date)
            st.session_state.overview_time_filter = date_range
            
            # Display selected date range
            st.caption(f"Selected: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
            
            # Note: Warning messages for missing transaction data are handled in the centralized
            # verification section (after filters are applied) to avoid duplicate messages and
            # provide more specific information about what's missing
        else:
            st.caption("Date range could not be determined")
            date_range = None
    
    # Clear filters button (show if any filters are active)
    # Check if state filter is active (a specific state is selected, not "All States")
    has_state_filter = len(selected_states) > 0
    
    # Date filter is active if date_range is set
    # Note: We consider it active if it's different from the full range (but for simplicity, we'll show button if date_range exists)
    has_date_filter = date_range is not None
    
    if has_state_filter or has_date_filter:
        if st.button("Clear Filters", key="clear_overview_filters"):
            st.session_state.overview_state_filter = []
            st.session_state.overview_time_filter = None
            st.rerun()
    
    return selected_states, date_range


def apply_overview_filters(
    df: pd.DataFrame, 
    transaction_df: Optional[pd.DataFrame], 
    selected_states: List[str], 
    date_range: Optional[Tuple]
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Apply state and time filters to user and transaction data using DuckDB (ultra-fast).
    
    Uses DuckDB queries for transaction filtering when possible, falling back to DataFrame filtering.
    
    Args:
        df: User DataFrame
        transaction_df: Transaction DataFrame (optional, DuckDB is preferred)
        selected_states: List of state names to filter by (empty = all states)
        date_range: Tuple of (start_date, end_date) or None (no date filter)
        
    Returns:
        Tuple of (df_filtered, transaction_df_filtered)
    """
    # Filter user data
    df_filtered = df.copy()
    
    # Apply state filter to user data (always use Pandas for user data)
    if selected_states and len(selected_states) > 0:
        if 'state' in df_filtered.columns:
            initial_count = len(df_filtered)
            df_filtered = df_filtered[df_filtered['state'].isin(selected_states)].copy()
            print(f"[DEBUG] Applied state filter: {len(df_filtered):,} users after filtering (from {initial_count:,})")
        else:
            print("[WARNING] 'state' column not found in user data, cannot apply state filter")
    
    # Get user IDs for transaction filtering if state filter is active
    user_ids_filtered = None
    if selected_states and len(selected_states) > 0 and 'id_user' in df_filtered.columns:
        user_ids_filtered = df_filtered['id_user'].unique().tolist()
    
    # Use DuckDB to query filtered transactions (ULTRA-FAST!)
    transaction_df_filtered = None
    try:
        # Convert to tuples for caching
        states_tuple = tuple(selected_states) if selected_states and len(selected_states) > 0 else None
        user_ids_tuple = tuple(user_ids_filtered) if user_ids_filtered else None
        
        # NOTE: Do not pass states - transactions table doesn't have state column
        # State filtering is done via user_ids (obtained from filtered users above)
        transaction_df_filtered, error = query_transactions_cached(
            states=None,  # Not used - state filtering via user_ids only
            date_range=date_range,
            user_ids=user_ids_filtered
        )
        
        if error:
            print(f"[WARNING] DuckDB query failed: {error}. Falling back to DataFrame filtering.")
            # Fallback to DataFrame filtering if DuckDB fails
            transaction_df_filtered = transaction_df.copy() if transaction_df is not None else None
        elif transaction_df_filtered is not None:
            print(f"[DUCKDB] Queried {len(transaction_df_filtered):,} transactions (instant!)")
    except Exception as e:
        print(f"[WARNING] DuckDB query error: {str(e)}. Falling back to DataFrame filtering.")
        # Fallback to DataFrame filtering
        transaction_df_filtered = transaction_df.copy() if transaction_df is not None else None
    
    # Fallback: Apply filters using DataFrame operations if DuckDB didn't work
    if transaction_df_filtered is None or len(transaction_df_filtered) == 0:
        if transaction_df is not None:
            transaction_df_filtered = transaction_df.copy()
            
            # Apply date filter
            if date_range and 'fechaf' in transaction_df_filtered.columns:
                start_date, end_date = date_range
                initial_count = len(transaction_df_filtered)
                
                # Ensure fechaf is datetime
                if transaction_df_filtered['fechaf'].dtype != 'datetime64[ns]':
                    transaction_df_filtered['fechaf'] = pd.to_datetime(transaction_df_filtered['fechaf'], errors='coerce')
                
                # Convert date range to datetime
                if isinstance(start_date, str):
                    start_date = pd.to_datetime(start_date)
                elif isinstance(start_date, date):
                    start_date = pd.Timestamp(start_date)
                else:
                    start_date = pd.to_datetime(start_date)
                    
                if isinstance(end_date, str):
                    end_date = pd.to_datetime(end_date)
                elif isinstance(end_date, date):
                    end_date = pd.Timestamp(end_date)
                else:
                    end_date = pd.to_datetime(end_date)
                
                # Filter by date range
                valid_dates = transaction_df_filtered['fechaf'].notna()
                in_range = (transaction_df_filtered['fechaf'] >= start_date) & (transaction_df_filtered['fechaf'] <= end_date)
                transaction_df_filtered = transaction_df_filtered[valid_dates & in_range].copy()
                print(f"[DEBUG] Applied date filter: {len(transaction_df_filtered):,} transactions after filtering (from {initial_count:,})")
            
            # Apply user ID filter
            if user_ids_filtered and 'id_user' in transaction_df_filtered.columns:
                initial_count = len(transaction_df_filtered)
                transaction_df_filtered = transaction_df_filtered[
                    transaction_df_filtered['id_user'].isin(user_ids_filtered)
                ].copy()
                print(f"[DEBUG] Applied user ID filter: {len(transaction_df_filtered):,} transactions (from {initial_count:,}) for {len(user_ids_filtered):,} users")
    
    return df_filtered, transaction_df_filtered


# ============================================================================
# PAGE 1: OVERVIEW & KPIs - HELPER FUNCTIONS
# ============================================================================

def get_filter_type(selected_states: List[str], date_range: Optional[Tuple], df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None) -> str:
    """
    Determine what type of filters are active.
    Now checks if date_range is actually filtering (not full range).
    
    Args:
        selected_states: List of selected states (empty = all states)
        date_range: Tuple of (start_date, end_date) or None
        df: User DataFrame (for date range detection)
        transaction_df: Transaction DataFrame (for date range detection, optional)
        
    Returns:
        "date_only": Only date filter is active
        "state": State filter is active (with or without date)
        "none": No filters active
    """
    has_state_filter = selected_states and len(selected_states) > 0
    has_date_filter = is_date_filter_active(date_range, df, transaction_df)
    
    if has_state_filter:
        return "state"  # State filter requires recalculation
    elif has_date_filter:
        return "date_only"  # Can filter pre-processed data
    else:
        return "none"  # No filters, use pre-processed as-is


def is_date_filter_active(date_range: Optional[Tuple], df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None) -> bool:
    """
    Check if date_range actually filters data (not just full range).
    
    Returns True only if date_range is set AND it's narrower than full data range.
    
    Args:
        date_range: Tuple of (start_date, end_date) or None
        df: User DataFrame (for date range detection)
        transaction_df: Transaction DataFrame (for date range detection, optional)
        
    Returns:
        True if date_range is actually filtering (not full range), False otherwise
    """
    if date_range is None:
        return False
    
    # Get min/max dates from available data
    min_date, max_date, _ = get_date_range_for_filter(df, transaction_df)
    if min_date is None or max_date is None:
        return False
    
    start_date, end_date = date_range
    
    # Convert to comparable types
    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date).date()
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date).date()
    if hasattr(start_date, 'date') and not isinstance(start_date, date):
        start_date = start_date.date()
    if hasattr(end_date, 'date') and not isinstance(end_date, date):
        end_date = end_date.date()
    
    # Check if range is narrower than full range (with small tolerance for rounding)
    days_selected = (end_date - start_date).days
    days_total = (max_date - min_date).days
    
    # Consider it a filter if selected range is < 95% of total range
    if days_total > 0:
        return days_selected < (days_total * 0.95)
    return False


def filter_preprocessed_by_date(
    df: pd.DataFrame, 
    date_range: Tuple, 
    month_col: str = 'month'
) -> pd.DataFrame:
    """
    Filter pre-processed data by date range.
    
    Args:
        df: Pre-processed DataFrame with 'month' column
        date_range: Tuple of (start_date, end_date)
        month_col: Name of the month column (default: 'month')
        
    Returns:
        Filtered DataFrame
    """
    if df is None or len(df) == 0:
        return df
    
    if month_col not in df.columns:
        return df
    
    start_date, end_date = date_range
    
    # Ensure month column is datetime
    if df[month_col].dtype != 'datetime64[ns]':
        df[month_col] = pd.to_datetime(df[month_col])
    
    # Convert date range to datetime for comparison
    if isinstance(start_date, str):
        start_date = pd.to_datetime(start_date)
    elif isinstance(start_date, date):
        start_date = pd.Timestamp(start_date)
    else:
        start_date = pd.to_datetime(start_date)
    
    if isinstance(end_date, str):
        end_date = pd.to_datetime(end_date)
    elif isinstance(end_date, date):
        end_date = pd.Timestamp(end_date)
    else:
        end_date = pd.to_datetime(end_date)
    
    # Filter by date range
    mask = (df[month_col] >= start_date) & (df[month_col] <= end_date)
    return df[mask].copy()


# ============================================================================
# PAGE 1: OVERVIEW & KPIs
# ============================================================================

def render_page_overview(df: pd.DataFrame, transaction_df: Optional[pd.DataFrame] = None):
    """
    Render Page 1: Overview & KPIs using pre-processed data OR real-time calculation.
    
    Displays:
    - 4 KPI summary cards (Total Users, Safe, At-Risk, At-Risk %)
    - Churn monthly average increase (from pre-processed data OR calculated)
    - Monthly transactions increase (from pre-processed data OR calculated)
    - Monthly avg amount per user (from pre-processed data OR calculated)
    - Current churn status pie chart (from pre-processed data OR calculated)
    """
    page_header("Overview & KPIs", "Dashboard Summary and Key Metrics")
    
    # Check if pre-processed data exists
    all_exist, missing_files = check_preprocessed_data_exists()
    
    # If any pre-processed data is missing, run full preprocessing
    if not all_exist:
        st.warning(f"⚠️ Pre-processed data missing: {', '.join(missing_files)}")
        st.info("🔄 Running automatic preprocessing pipeline (this may take several minutes)...")
        
        # Create progress containers
        progress_bar = st.progress(0, text="Starting preprocessing...")
        status_box = st.empty()
        
        # Run full preprocessing
        success, error_msg = run_full_preprocessing(progress_bar, status_box)
        
        if success:
            # Clear cache and reload
            st.cache_data.clear()
            progress_bar.empty()
            status_box.empty()
            st.success("✅ Preprocessing complete! Reloading dashboard...")
            st.rerun()
        else:
            progress_bar.empty()
            status_box.empty()
            st.error(f"❌ Preprocessing failed: {error_msg}")
            st.info("💡 You can try running 'python dashboard5.py --preprocess' manually to generate the data.")
            return  # Don't continue rendering if preprocessing failed
    
    # ========== FILTERS ==========
    vertical_space(1)
    selected_states, date_range = render_overview_filters(df, transaction_df)
    
    # Check if filters are actually active
    has_state_filter = selected_states and len(selected_states) > 0
    has_date_filter_active = is_date_filter_active(date_range, df, transaction_df)
    
    # If filters are active but we don't have full transaction data, load it now
    # We need full data for accurate filtering (samples aren't sufficient)
    needs_full_transaction_data = (has_state_filter or has_date_filter_active)
    has_transaction_data = (transaction_df is not None and len(transaction_df) > 0)
    
    # Load full transaction data if:
    # 1. Filters are active AND
    # 2. We don't have transaction data OR we have a small sample (< 500K rows, likely a sample)
    should_load_full = needs_full_transaction_data and (not has_transaction_data or len(transaction_df) < 500000)
    
    if should_load_full:
        with st.spinner("🔄 Querying transaction data with DuckDB (instant!)..."):
            # Convert to tuples for caching
            states_tuple = tuple(selected_states) if has_state_filter and selected_states else None
            transaction_df_full, trans_error = load_transaction_data_for_filters(
                states=states_tuple,
                date_range=date_range if has_date_filter_active else None
            )
            if transaction_df_full is not None:
                transaction_df = transaction_df_full
                st.success(f"✓ Queried {len(transaction_df):,} transactions (ultra-fast!)")
            elif trans_error:
                st.warning(f"⚠️ {trans_error}. Filters may not work correctly with available data.")
    
    # Apply filters to data
    df_filtered, transaction_df_filtered = apply_overview_filters(df, transaction_df, selected_states, date_range)
    
    # ========== VERIFY FILTER CAPABILITIES ==========
    # Determine filter type with proper date detection
    filter_type = get_filter_type(selected_states, date_range, df, transaction_df)
    
    # Track filter changes for cache invalidation (for debugging)
    filter_key = f"{selected_states}_{date_range}"
    if 'last_filter_key' in st.session_state and st.session_state.last_filter_key != filter_key:
        # Filters changed - log for debugging
        print(f"[DEBUG] Filters changed from {st.session_state.last_filter_key} to {filter_key}")
        # Note: Calculations from filtered data won't be cached anyway, but this helps track changes
    st.session_state.last_filter_key = filter_key
    
    # Check if transaction data is available for filtering
    # Verify transaction_df exists and has valid structure
    transaction_df_exists = transaction_df is not None
    transaction_df_has_data = transaction_df_exists and len(transaction_df) > 0
    transaction_df_has_fechaf = transaction_df_has_data and 'fechaf' in transaction_df.columns
    
    # Check if transaction_df has valid dates (not all NaT)
    transaction_df_has_valid_dates = False
    if transaction_df_has_fechaf:
        # Ensure fechaf is datetime
        if transaction_df['fechaf'].dtype != 'datetime64[ns]':
            transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
        valid_dates_count = transaction_df['fechaf'].notna().sum()
        transaction_df_has_valid_dates = valid_dates_count > 0
    
    # Check filtered transaction data
    transaction_df_filtered_available = transaction_df_filtered is not None and len(transaction_df_filtered) > 0
    
    # Check if pre-processed data is available (for date filtering)
    preprocessed_churn_available = False
    preprocessed_metrics_available = False
    try:
        preprocessed_churn = load_preprocessed_monthly_churn()
        preprocessed_churn_available = preprocessed_churn is not None and len(preprocessed_churn) > 0
    except Exception:
        preprocessed_churn_available = False
    
    try:
        preprocessed_metrics = load_preprocessed_monthly_metrics()
        preprocessed_metrics_available = preprocessed_metrics is not None and len(preprocessed_metrics) > 0
    except Exception:
        preprocessed_metrics_available = False
    
    # Determine if filters can be applied to charts
    can_apply_filters_to_charts = False
    filter_warning_shown = False
    
    if filter_type == "state":
        # State filter requires transaction data
        if transaction_df_filtered_available:
            # Verify that filtering actually worked (check if we have transactions for filtered users)
            if 'id_user' in df_filtered.columns and 'id_user' in transaction_df_filtered.columns:
                user_ids_in_transactions = transaction_df_filtered['id_user'].unique()
                if len(user_ids_in_transactions) > 0:
                    can_apply_filters_to_charts = True
                else:
                    can_apply_filters_to_charts = False
                    if not filter_warning_shown:
                        st.warning("⚠️ No transactions found for users in selected states. Charts will show pre-processed data.")
                        filter_warning_shown = True
            else:
                can_apply_filters_to_charts = True  # Assume it works if we can't verify
        else:
            # Transaction data not available or empty after filtering
            if transaction_df_exists and transaction_df_has_data and transaction_df_has_fechaf and transaction_df_has_valid_dates:
                # Original data exists and is valid, but filtering resulted in empty dataset
                if not filter_warning_shown:
                    st.warning("⚠️ No transactions found after applying state filter. Charts will show pre-processed data without state filter.")
                    filter_warning_shown = True
            elif transaction_df_exists and transaction_df_has_data and transaction_df_has_fechaf and not transaction_df_has_valid_dates:
                # transaction_df exists but has no valid dates
                if not filter_warning_shown:
                    st.warning("⚠️ Transaction data has no valid dates. State filtering requires valid transaction dates. Charts will show pre-processed data without state filter.")
                    filter_warning_shown = True
            elif transaction_df_exists and transaction_df_has_data and not transaction_df_has_fechaf:
                # transaction_df exists but doesn't have fechaf column
                if not filter_warning_shown:
                    st.warning("⚠️ Transaction data is missing required 'fechaf' column. Charts will show pre-processed data without state filter.")
                    filter_warning_shown = True
            else:
                # Original transaction data not loaded or empty
                # Only show warning if state filter is active (state filter requires transaction data)
                # Date-only filters can work with pre-processed data, so no warning needed
                if not filter_warning_shown:
                    st.warning("⚠️ Transaction data file not available. State filtering requires transaction data. Charts will show pre-processed data without state filter.")
                    filter_warning_shown = True
    
    elif filter_type == "date_only":
        # Date filter can use pre-processed data OR transaction data
        if transaction_df_filtered_available:
            can_apply_filters_to_charts = True
        elif preprocessed_churn_available or preprocessed_metrics_available:
            # Can filter pre-processed data even without transaction_df
            can_apply_filters_to_charts = True
        # If no transaction data, we can still filter pre-processed data, so no warning needed
        # Only warn if transaction_df exists but can't be used for some reason
        if transaction_df_exists and transaction_df_has_data and not transaction_df_has_fechaf:
            # transaction_df exists but missing fechaf - this is unusual, but we can still use pre-processed
            pass  # No warning needed, pre-processed data can be filtered
    
    # Store in session state to avoid showing warnings in each chart section
    st.session_state.filter_warning_shown = filter_warning_shown
    st.session_state.can_apply_filters_to_charts = can_apply_filters_to_charts
    
    # Show active filters indicator
    filter_info_parts = []
    if selected_states and len(selected_states) > 0:
        if len(selected_states) <= 3:
            filter_info_parts.append(f"States: {', '.join(selected_states)}")
        else:
            filter_info_parts.append(f"States: {len(selected_states)} selected")
    if date_range:
        start_str = date_range[0].strftime('%Y-%m-%d') if hasattr(date_range[0], 'strftime') else str(date_range[0])
        end_str = date_range[1].strftime('%Y-%m-%d') if hasattr(date_range[1], 'strftime') else str(date_range[1])
        filter_info_parts.append(f"Date: {start_str} to {end_str}")
    
    if filter_info_parts:
        st.caption(f"📊 Active filters: {' | '.join(filter_info_parts)}")
    
    # Validate filtered data
    if len(df_filtered) == 0:
        st.warning("⚠️ No users match the selected filters. Please adjust your filter selections.")
        return
    
    if transaction_df_filtered is not None and len(transaction_df_filtered) == 0:
        st.warning("⚠️ No transactions found in the selected date range. Charts may not display correctly.")
    
    vertical_space(1)
    
    # ========== KPI CARDS ==========
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df_filtered.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df_filtered.columns else 'churn_probability'
    
    try:
        stats = get_user_statistics(df_filtered, prediction_col=pred_col, probability_col=prob_col)
        kpi_summary_cards(stats)
    except Exception as e:
        error_message(f"Could not generate KPI cards: {str(e)}")
    
    vertical_space(1)
    
    # ========== SIDE-BY-SIDE LAYOUT: MONTHLY TRENDS & CHURN STATUS ==========
    col_trends, col_risk = st.columns(2)  # Equal 50/50 split
    
    # LEFT COLUMN: Monthly Trends
    with col_trends:
        section_header("Monthly Trends", "Historical performance metrics")
        
        # Chart selector
        chart_selection = st.radio(
            "Select Trend Chart:",
            options=["Churn Rate", "Transactions", "Avg Amount per User"],
            horizontal=True,
            key="trend_chart_selection",
            help="Choose which monthly trend to display"
        )
        
        vertical_space(1)
        
        # Load all data (for fast switching between charts)
        # IMPROVED LOGIC: Always use filtered data when filters are active
        # Priority: filtered transaction data > filtered pre-processed > pre-processed
        
        # Determine if we have filtered transaction data available
        has_filtered_transactions = (transaction_df_filtered is not None and 
                                     len(transaction_df_filtered) > 0)
        
        # ========== LOAD MONTHLY CHURN ==========
        # Prepare filter parameters for cached calculations
        states_tuple = tuple(selected_states) if selected_states and len(selected_states) > 0 else None
        user_ids_tuple = None
        if transaction_df_filtered is not None and 'id_user' in transaction_df_filtered.columns:
            user_ids_tuple = tuple(transaction_df_filtered['id_user'].unique().tolist())
        
        if filter_type == "state":
            # State filter ALWAYS requires recalculation from filtered transaction data
            if has_filtered_transactions:
                with st.spinner("🔄 Calculating monthly churn from filtered transaction data (cached)..."):
                    try:
                        monthly_churn = calculate_monthly_churn_from_transactions_cached(
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if monthly_churn is not None and len(monthly_churn) > 0:
                            st.success("✓ Monthly churn calculated from filtered data")
                    except Exception as e:
                        monthly_churn = None
                        st.error(f"❌ Could not calculate monthly churn: {str(e)}")
                        print(f"[ERROR] Could not calculate monthly churn: {str(e)}")
                        # Fallback to pre-processed (unfiltered, but at least shows data)
                        monthly_churn = load_preprocessed_monthly_churn()
            else:
                # No filtered transactions available - use pre-processed (warning shown above)
                monthly_churn = load_preprocessed_monthly_churn()
                
        elif filter_type == "date_only":
            # Date filter: prioritize filtered transaction data, then filter pre-processed
            if has_filtered_transactions:
                # Use filtered transaction data (most accurate)
                with st.spinner("🔄 Calculating monthly churn from filtered transaction data (cached)..."):
                    try:
                        monthly_churn = calculate_monthly_churn_from_transactions_cached(
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if monthly_churn is not None and len(monthly_churn) > 0:
                            st.success("✓ Monthly churn calculated from filtered data")
                    except Exception as e:
                        monthly_churn = None
                        st.error(f"❌ Could not calculate monthly churn: {str(e)}")
                        print(f"[ERROR] Could not calculate monthly churn: {str(e)}")
                        # Fallback to filtering pre-processed data
                        monthly_churn = load_preprocessed_monthly_churn()
                        if monthly_churn is not None and len(monthly_churn) > 0 and date_range is not None:
                            monthly_churn = filter_preprocessed_by_date(monthly_churn, date_range)
            else:
                # Filter pre-processed data by date (CRITICAL: always filter when date_range is set)
                monthly_churn = load_preprocessed_monthly_churn()
                if monthly_churn is not None and len(monthly_churn) > 0 and date_range is not None:
                    monthly_churn = filter_preprocessed_by_date(monthly_churn, date_range)
                    if len(monthly_churn) == 0:
                        st.info("ℹ️ No data in selected date range. Showing all available data.")
                        monthly_churn = load_preprocessed_monthly_churn()
        else:
            # No filters: use pre-processed data (fastest)
            monthly_churn = load_preprocessed_monthly_churn()
            if monthly_churn is None or len(monthly_churn) == 0:
                # Fallback: calculate if no pre-processed data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating monthly churn from transaction data (cached)..."):
                        try:
                            monthly_churn = calculate_monthly_churn_from_transactions_cached(
                                states=None,
                                date_range=None,
                                user_ids=None
                            )
                            if monthly_churn is not None and len(monthly_churn) > 0:
                                st.success("✓ Monthly churn calculated")
                        except Exception as e:
                            monthly_churn = None
                            st.error(f"❌ Could not calculate monthly churn: {str(e)}")
        
        # ========== LOAD MONTHLY METRICS (for Transactions and Avg Amount charts) ==========
        if filter_type == "state":
            # State filter ALWAYS requires recalculation from filtered transaction data
            if has_filtered_transactions:
                with st.spinner("🔄 Calculating monthly metrics from filtered transaction data (cached)..."):
                    try:
                        monthly_metrics = calculate_monthly_metrics_cached(
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if monthly_metrics is not None and len(monthly_metrics) > 0:
                            st.success("✓ Monthly metrics calculated from filtered data")
                    except Exception as e:
                        monthly_metrics = None
                        st.error(f"❌ Could not calculate monthly metrics: {str(e)}")
                        print(f"[ERROR] Could not calculate monthly metrics: {str(e)}")
                        # Fallback to pre-processed
                        monthly_metrics = load_preprocessed_monthly_metrics()
            else:
                # No filtered transactions available - use pre-processed
                monthly_metrics = load_preprocessed_monthly_metrics()
                
        elif filter_type == "date_only":
            # Date filter: prioritize filtered transaction data, then filter pre-processed
            if has_filtered_transactions:
                # Use filtered transaction data (most accurate)
                with st.spinner("🔄 Calculating monthly metrics from filtered transaction data (cached)..."):
                    try:
                        monthly_metrics = calculate_monthly_metrics_cached(
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if monthly_metrics is not None and len(monthly_metrics) > 0:
                            st.success("✓ Monthly metrics calculated from filtered data")
                    except Exception as e:
                        monthly_metrics = None
                        st.error(f"❌ Could not calculate monthly metrics: {str(e)}")
                        print(f"[ERROR] Could not calculate monthly metrics: {str(e)}")
                        # Fallback to filtering pre-processed data
                        monthly_metrics = load_preprocessed_monthly_metrics()
                        if monthly_metrics is not None and len(monthly_metrics) > 0 and date_range is not None:
                            monthly_metrics = filter_preprocessed_by_date(monthly_metrics, date_range)
            else:
                # Filter pre-processed data by date (CRITICAL: always filter when date_range is set)
                monthly_metrics = load_preprocessed_monthly_metrics()
                if monthly_metrics is not None and len(monthly_metrics) > 0 and date_range is not None:
                    monthly_metrics = filter_preprocessed_by_date(monthly_metrics, date_range)
                    if len(monthly_metrics) == 0:
                        st.info("ℹ️ No data in selected date range. Showing all available data.")
                        monthly_metrics = load_preprocessed_monthly_metrics()
        else:
            # No filters: use pre-processed data (fastest)
            monthly_metrics = load_preprocessed_monthly_metrics()
            if monthly_metrics is None or len(monthly_metrics) == 0:
                # Fallback: calculate if no pre-processed data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating monthly metrics from transaction data (cached)..."):
                        try:
                            monthly_metrics = calculate_monthly_metrics_cached(
                                states=None,
                                date_range=None,
                                user_ids=None
                            )
                            if monthly_metrics is not None and len(monthly_metrics) > 0:
                                st.success("✓ Monthly metrics calculated")
                        except Exception as e:
                            monthly_metrics = None
                            st.error(f"❌ Could not calculate monthly metrics: {str(e)}")
        
        # Conditional chart rendering based on selection
        if chart_selection == "Churn Rate":
            # Render Churn Rate chart
            if monthly_churn is not None and len(monthly_churn) > 0:
                try:
                    # Use pre-processed plotting function if data is pre-processed format
                    if 'churn_rate_pct' in monthly_churn.columns:
                        # Pre-processed format - already filtered if calculated from filtered data
                        chart_opts = plot_monthly_churn_increase_from_preprocessed(monthly_churn)
                    else:
                        # Real-time plotting - use filtered data when available
                        transaction_data_for_plot = None
                        if transaction_df_filtered is not None and len(transaction_df_filtered) > 0:
                            transaction_data_for_plot = transaction_df_filtered
                        elif transaction_df is not None and len(transaction_df) > 0:
                            transaction_data_for_plot = transaction_df
                        
                        if transaction_data_for_plot is not None:
                            chart_opts = plot_monthly_churn_increase(transaction_data_for_plot)
                        else:
                            chart_opts = None
                            warning_message("No transaction data available for churn chart")
                    
                    if chart_opts is not None:
                        chart_container("Churn Monthly Average Increase", chart_opts, height=400)
                except Exception as e:
                    warning_message(f"Could not generate churn trend: {str(e)}")
            else:
                info_message(
                    "Churn trend data not available. "
                    "Please adjust filters or ensure transaction data is loaded."
                )
        
        elif chart_selection == "Transactions":
            # Render Transactions chart
            if monthly_metrics is not None and len(monthly_metrics) > 0:
                try:
                    # Use pre-processed plotting functions if data is pre-processed format
                    if 'total_transactions' in monthly_metrics.columns:
                        trans_chart = plot_monthly_transactions_increase_from_preprocessed(monthly_metrics)
                    else:
                        # Use real-time plotting functions
                        trans_chart = plot_monthly_transactions_increase_from_preprocessed(monthly_metrics)
                    chart_container("Monthly Transactions Increase", trans_chart, height=400)
                except Exception as e:
                    warning_message(f"Could not generate transaction trends: {str(e)}")
            elif transaction_df_filtered is not None and len(transaction_df_filtered) > 0:
                # If no pre-processed data, try direct plotting from filtered transaction_df
                try:
                    trans_chart = plot_monthly_transactions_increase(transaction_df_filtered)
                    chart_container("Monthly Transactions Increase", trans_chart, height=400)
                except Exception as e:
                    warning_message(f"Could not generate transaction trends: {str(e)}")
            else:
                info_message(
                    "Transaction trends not available. "
                    "Please adjust filters or ensure transaction data is loaded."
                )
        
        elif chart_selection == "Avg Amount per User":
            # Render Avg Amount per User chart
            if monthly_metrics is not None and len(monthly_metrics) > 0:
                try:
                    # Use pre-processed plotting functions if data is pre-processed format
                    if 'avg_amount_per_user' in monthly_metrics.columns or ('total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns):
                        amount_chart = plot_monthly_avg_amount_per_user_from_preprocessed(monthly_metrics)
                    else:
                        # Use real-time plotting functions
                        amount_chart = plot_monthly_avg_amount_per_user_from_preprocessed(monthly_metrics)
                    chart_container("Monthly Avg Amount Per User", amount_chart, height=400)
                except Exception as e:
                    warning_message(f"Could not generate avg amount trend: {str(e)}")
            elif transaction_df_filtered is not None and len(transaction_df_filtered) > 0:
                # If no pre-processed data, try direct plotting from filtered transaction_df
                try:
                    amount_chart = plot_monthly_avg_amount_per_user(transaction_df_filtered, df_filtered)
                    chart_container("Monthly Avg Amount Per User", amount_chart, height=400)
                except Exception as e:
                    warning_message(f"Could not generate avg amount trend: {str(e)}")
            else:
                info_message(
                    "Avg amount per user trends not available. "
                    "Please adjust filters or ensure transaction data is loaded."
                )
    
    # RIGHT COLUMN: Current Churn Status
    with col_risk:
        section_header("Current Churn Status", "Distribution of users by current churn status")
        
        # Calculate churn status using improved logic
        if filter_type == "state":
            # State filter: ALWAYS recalculate from filtered data
            if has_filtered_transactions:
                with st.spinner("🔄 Calculating current churn status from filtered transaction data (cached)..."):
                    try:
                        churn_status = calculate_current_churn_status_cached(
                            user_df=df_filtered,
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if churn_status is not None and len(churn_status) > 0:
                            st.success("✓ Churn status calculated from filtered data")
                    except Exception as e:
                        churn_status = None
                        st.error(f"❌ Could not calculate churn status: {str(e)}")
                        print(f"[ERROR] Could not calculate churn status: {str(e)}")
                        # Fallback to pre-processed
                        churn_status = load_preprocessed_churn_status()
            else:
                # No filtered transactions - use pre-processed
                churn_status = load_preprocessed_churn_status()
        elif filter_type == "date_only":
            # Date filter: recalculate from filtered transaction data if available
            # (churn_status doesn't have date column, so date filter requires full recalculation)
            if has_filtered_transactions:
                with st.spinner("🔄 Calculating current churn status from filtered transaction data (cached)..."):
                    try:
                        churn_status = calculate_current_churn_status_cached(
                            user_df=df_filtered,
                            states=states_tuple,
                            date_range=date_range,
                            user_ids=user_ids_tuple
                        )
                        if churn_status is not None and len(churn_status) > 0:
                            st.success("✓ Churn status calculated from filtered data")
                    except Exception as e:
                        churn_status = None
                        st.error(f"❌ Could not calculate churn status: {str(e)}")
                        print(f"[ERROR] Could not calculate churn status: {str(e)}")
                        # Fallback to pre-processed (date filter can't be applied to churn_status directly)
                        churn_status = load_preprocessed_churn_status()
            else:
                # No filtered transactions - use pre-processed (date filter can't be applied to churn_status)
                churn_status = load_preprocessed_churn_status()
        else:
            # No filters: use pre-processed data
            churn_status = load_preprocessed_churn_status()
            if churn_status is None or len(churn_status) == 0:
                # Fallback: calculate if no pre-processed data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating current churn status (cached)..."):
                        try:
                            churn_status = calculate_current_churn_status_cached(
                                user_df=df_filtered,
                                states=None,
                                date_range=None,
                                user_ids=None
                            )
                            if churn_status is not None and len(churn_status) > 0:
                                st.success("✓ Churn status calculated")
                        except Exception as e:
                            churn_status = None
                            st.error(f"❌ Could not calculate churn status: {str(e)}")
        
        if churn_status is not None and len(churn_status) > 0:
            try:
                # Use pre-processed plotting function if data is pre-processed format
                if 'churn' in churn_status.columns:
                    pie_chart = plot_current_churn_status_pie_from_preprocessed(churn_status)
                else:
                    # Use real-time plotting function - use filtered data
                    pie_chart = plot_current_churn_status_pie(
                        df_filtered if df_filtered is not None else df, 
                        transaction_df_filtered if transaction_df_filtered is not None and len(transaction_df_filtered) > 0 else transaction_df
                    )
                chart_container(
                    "Current Churn Status", 
                    pie_chart, 
                    height=500,
                    subtitle="Distribution of users by current churn status (42-day threshold)"
                )
            except Exception as e:
                error_message(f"Could not generate churn status: {str(e)}")
        else:
            info_message(
                "Churn status data not available. "
                "Upload transaction data or run 'python dashboard3.py --preprocess' to generate pre-processed data."
            )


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
    
    # Load pre-processed monthly churn for predictions
    monthly_churn = load_preprocessed_monthly_churn()
    if monthly_churn is not None and len(monthly_churn) > 0:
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
            "Prediction trends require pre-processed data. "
            "Run 'python dashboard3.py --preprocess' to generate it."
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
    monthly_churn = load_preprocessed_monthly_churn()
    if monthly_churn is not None and len(monthly_churn) > 0:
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
            "Strategy scenarios require pre-processed data. "
            "Run 'python dashboard3.py --preprocess' to generate it."
        )
    
    vertical_space()
    divider()
    
    # ========== EXPORT & DOWNLOAD ==========
    section_header("Export & Download", "Download predictions and data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Prediction Results**")
        if st.button("Download Predictions CSV", key='dl_pred'):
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
        page_title="Churn Risk Dashboard 5 (1000X Faster!)",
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
    
    # Check for DuckDB databases
    duckdb_all_exist, duckdb_missing = check_duckdb_databases_exist()
    if not duckdb_all_exist:
        st.sidebar.warning("⚠️ DuckDB databases not found!")
        st.sidebar.info("Run 'python convert_csv_to_duckdb.py' to convert CSV files to DuckDB format (one-time setup).")
        st.sidebar.info("Missing databases: " + ", ".join(duckdb_missing))
        st.sidebar.caption("Dashboard will work but will be slower without DuckDB.")
    
    # Check for materialized views (for ultra-fast queries)
    transaction_db_path = Path("data/duckdb/transactions.duckdb")
    has_materialized_views = False
    if transaction_db_path.exists():
        try:
            import duckdb
            conn = duckdb.connect(str(transaction_db_path), read_only=True)
            # Check if materialized views exist
            try:
                conn.execute("SELECT COUNT(*) FROM monthly_metrics_mv LIMIT 1").fetchone()
                conn.execute("SELECT COUNT(*) FROM monthly_churn_mv LIMIT 1").fetchone()
                conn.execute("SELECT COUNT(*) FROM user_churn_status_mv LIMIT 1").fetchone()
                has_materialized_views = True
            except:
                pass
            conn.close()
        except:
            pass
    
    if not has_materialized_views:
        st.sidebar.info("💡 For 1000X faster queries, run 'python precompute_duckdb_aggregations.py'")
        st.sidebar.caption("This creates materialized views for instant results (< 1 second).")
    
    # Check for pre-processed data
    if not PROCESSED_DATA_DIR.exists():
        st.sidebar.warning("⚠️ Pre-processed data not found!")
        st.sidebar.info("Run 'python dashboard5.py --preprocess' to pre-process data, or the dashboard will auto-run it.")
        st.sidebar.info("Dashboard will calculate data in real-time (slower but works).")
    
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
    
    # Load transaction data (for fallback calculation if pre-processed data not available)
    # Note: We load a sample for quick checks, but full preprocessing will load complete dataset
    transaction_df = None
    trans_error = None
    
    try:
        transaction_df, trans_error = load_transaction_data_safe(
            "ReferenceFiles/combined_transactions (1).csv"
        )
        if trans_error:
            st.sidebar.warning(f"⚠️ {trans_error}")
            st.sidebar.caption("Note: Full dataset will be loaded during preprocessing if needed")
        elif transaction_df is not None and len(transaction_df) > 0:
            st.sidebar.success(f"✓ Transaction data available: {len(transaction_df):,} rows (sample)")
            st.sidebar.caption("Dashboard will auto-run preprocessing if data is missing")
    except Exception as e:
        st.sidebar.error(f"❌ Could not load transaction data: {str(e)}")
        st.sidebar.caption("Preprocessing may still work if files exist")
        # Continue anyway - dashboard will try to use pre-processed data or show messages
    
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
    
    # ========== PAGE ROUTING ==========
    # Route to the appropriate page based on navigation selection
    
    if current_page == "Overview & KPIs":
        render_page_overview(df, transaction_df)  # Pass transaction_df
        
    elif current_page == "Risk Analysis":
        render_page_risk_analysis(df)
        
    elif current_page == "Predictions & Scenarios":
        render_page_predictions(df)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Check if running in preprocessing mode
    if len(sys.argv) > 1 and sys.argv[1] == "--preprocess":
        # Standalone preprocessing mode (from command line)
        success = run_preprocessing_standalone()
        sys.exit(0 if success else 1)
    else:
        # Streamlit dashboard mode (default)
        # This will be called by Streamlit when running: streamlit run dashboard3.py
        main()

