"""
Churn Risk Dashboard 6 - Month-Based Date Filter

This is a consolidated dashboard that combines both dashboard and preprocessing
functionality in a single file. It automatically runs preprocessing when needed.

This dashboard is identical to Dashboard 3, except it uses a month-based date filter
instead of a day-based filter. The date range slider operates on months (0 to N months)
rather than days (0 to 364 days).

USAGE:
- Streamlit Dashboard: streamlit run dashboard6.py
- Standalone Preprocessing: python dashboard6.py --preprocess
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
from datetime import date, datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go

# Import our modules
from src.data_loader import (
    load_user_data,
    load_transaction_data,
    calculate_monthly_churn_from_transactions,
    calculate_current_churn_status,
    aggregate_monthly_metrics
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
    styled_dataframe, top_n_table,
    success_message, error_message, info_message, warning_message,
    loading_spinner, vertical_space, divider, get_color_scheme, strategy_card,
    page_data_source_info, render_page_footer_data_source
)

# Get color scheme for styling
COLORS = get_color_scheme()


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
        print(f"\nYou can now run: streamlit run dashboard6.py")
        print("The dashboard will load pre-processed data (much faster!)\n")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Preprocessing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


@st.cache_data(show_spinner=False)
def load_preprocessed_monthly_churn() -> Optional[pd.DataFrame]:
    """Load pre-processed monthly churn data."""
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


@st.cache_data(show_spinner=False)
def load_preprocessed_churn_status() -> Optional[pd.DataFrame]:
    """Load pre-processed current churn status."""
    status_file = PROCESSED_DATA_DIR / "current_churn_status.csv"
    if not status_file.exists():
        return None
    try:
        df = pd.read_csv(status_file)
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load churn status: {str(e)}")
        return None


@st.cache_data(show_spinner=False)
def load_preprocessed_monthly_metrics() -> Optional[pd.DataFrame]:
    """Load pre-processed monthly metrics."""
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


def load_transaction_data_for_filters(file_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load FULL transaction data when filters are active.
    Optimized for large files (2GB+).
    
    Args:
        file_path: Path to transaction data file
    
    Returns:
        Tuple of (transaction_df, error_message)
    """
    try:
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            return None, "Transaction file not found"
        
        # Check file size for info (but don't block loading)
        file_size_mb = file_path_obj.stat().st_size / (1024 * 1024)
        file_size_gb = file_size_mb / 1024
        
        print(f"[INFO] Loading FULL transaction dataset ({file_size_gb:.2f}GB / {file_size_mb:.0f}MB) for filtering...")
        print(f"[INFO] This may take several minutes for large files. Please be patient...")
        
        # Load with memory optimizations for large files
        # Use chunking for very large files to avoid memory issues
        if file_size_mb > 1000:  # > 1GB - use chunking
            print(f"[INFO] Large file detected. Loading in chunks...")
            chunks = []
            chunk_size = 500000  # 500K rows per chunk
            
            try:
                for i, chunk in enumerate(pd.read_csv(file_path_obj, chunksize=chunk_size, low_memory=False)):
                    # Convert fechaf to datetime immediately for each chunk
                    if 'fechaf' in chunk.columns:
                        chunk['fechaf'] = pd.to_datetime(chunk['fechaf'], errors='coerce')
                    chunks.append(chunk)
                    
                    if (i + 1) % 10 == 0:
                        print(f"[INFO] Loaded chunk {i+1} ({len(chunks) * chunk_size:,} rows processed so far)...")
                
                # Combine all chunks
                print(f"[INFO] Combining {len(chunks)} chunks...")
                df = pd.concat(chunks, ignore_index=True)
                print(f"[INFO] Combined dataset: {len(df):,} rows")
                
            except MemoryError:
                return None, f"Not enough memory to load {file_size_gb:.2f}GB file. Try using pre-processed data or increase available memory."
        else:
            # For smaller files (< 1GB), load directly with optimizations
            df = pd.read_csv(file_path_obj, low_memory=False)
        
        # CRITICAL: Convert fechaf to datetime if not already done
        if 'fechaf' in df.columns:
            if df['fechaf'].dtype != 'datetime64[ns]':
                print(f"[INFO] Converting fechaf to datetime...")
                df['fechaf'] = pd.to_datetime(df['fechaf'], errors='coerce')
            
            valid_dates = df['fechaf'].notna().sum()
            print(f"[INFO] Loaded {len(df):,} transactions. Valid dates: {valid_dates:,}")
            
            if valid_dates == 0:
                return None, "No valid dates found in transaction data"
        else:
            return None, "Column 'fechaf' not found in transaction data"
        
        print(f"[SUCCESS] Successfully loaded {len(df):,} transactions ({file_size_gb:.2f}GB)")
        return df, None
        
    except MemoryError as e:
        file_size_gb = file_path_obj.stat().st_size / (1024 * 1024 * 1024) if file_path_obj.exists() else 0
        return None, f"Out of memory loading {file_size_gb:.2f}GB file. Try closing other applications or use pre-processed data."
    except Exception as e:
        return None, f"Could not load transactions: {str(e)}"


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
# MEXICAN STATE MAPPING AND MAP FUNCTIONS
# ============================================================================

def get_mexican_state_mapping() -> Dict[str, str]:
    """
    Map 2-letter state codes to full Mexican state names.
    
    Returns:
        Dictionary mapping state codes (e.g., 'EM') to full names (e.g., 'Estado de México')
    """
    return {
        'EM': 'Estado de México',
        'NL': 'Nuevo León',
        'VE': 'Veracruz',
        'JA': 'Jalisco',
        'BC': 'Baja California',
        'DF': 'Ciudad de México',
        'PU': 'Puebla',
        'TM': 'Tamaulipas',
        'SO': 'Sonora',
        'CH': 'Chihuahua',
        'CO': 'Coahuila',
        'CS': 'Chiapas',
        'GT': 'Guanajuato',
        'SI': 'Sinaloa',
        'GR': 'Guerrero',
        'MI': 'Michoacán',
        'YU': 'Yucatán',
        'SL': 'San Luis Potosí',
        'QR': 'Quintana Roo',
        'HG': 'Hidalgo',
        'TB': 'Tabasco',
        'DG': 'Durango',
        'QT': 'Querétaro',
        'MO': 'Morelos',
        'OA': 'Oaxaca',
        'AG': 'Aguascalientes',
        'TL': 'Tlaxcala',
        'CL': 'Colima',
        'ZA': 'Zacatecas',
        'BS': 'Baja California Sur',
        'CM': 'Campeche'
    }


def plot_mexican_state_map(
    user_df: pd.DataFrame,
    metric: str = "User Count",
    state_col: str = 'state'
) -> go.Figure:
    """
    Create a choropleth map of Mexico showing states colored by metric.
    Uses GeoJSON for actual state shapes with white background.
    
    Args:
        user_df: User DataFrame with state column
        metric: Metric to display ("User Count", "Churn Rate", "Risk Percentage")
        state_col: Column name for state (default: 'state')
        
    Returns:
        Plotly figure object for the map
    """
    import requests
    import json
    
    if state_col not in user_df.columns:
        raise ValueError(f"State column '{state_col}' not found in DataFrame")
    
    # Get state mapping (code to full name)
    state_mapping = get_mexican_state_mapping()
    
    # Reverse mapping (full name to code) for GeoJSON matching
    name_to_code = {v: k for k, v in state_mapping.items()}
    
    # Aggregate data by state based on metric
    if metric == "User Count":
        state_data = user_df.groupby(state_col).size().reset_index(name='value')
        value_name = "User Count"
        color_scale = "Blues"
        
    elif metric == "Churn Rate":
        if 'churn' not in user_df.columns:
            raise ValueError("'churn' column required for Churn Rate metric")
        state_data = user_df.groupby(state_col).agg({
            'churn': ['sum', 'count']
        }).reset_index()
        state_data.columns = [state_col, 'churn_count', 'total_users']
        state_data['value'] = (state_data['churn_count'] / state_data['total_users'] * 100).round(2)
        value_name = "Churn Rate (%)"
        color_scale = "Reds"
        
    elif metric == "Risk Percentage":
        prob_col = 'xgb_probability' if 'xgb_probability' in user_df.columns else 'churn_probability'
        if prob_col not in user_df.columns:
            raise ValueError(f"Probability column '{prob_col}' required for Risk Percentage metric")
        state_data = user_df.groupby(state_col)[prob_col].mean().reset_index()
        state_data['value'] = (state_data[prob_col] * 100).round(2)
        value_name = "Risk Percentage (%)"
        color_scale = "Oranges"
        
    else:
        raise ValueError(f"Invalid metric: {metric}. Must be 'User Count', 'Churn Rate', or 'Risk Percentage'")
    
    # Convert state codes to full names for display
    state_data['state_name'] = state_data[state_col].map(state_mapping)
    state_data['state_name'] = state_data['state_name'].fillna(state_data[state_col])
    
    # Load Mexico GeoJSON from URL
    geojson_url = "https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json"
    try:
        response = requests.get(geojson_url, timeout=10)
        mexico_geojson = response.json()
    except Exception as e:
        raise ValueError(f"Could not load Mexico GeoJSON: {str(e)}")
    
    # Create mapping from GeoJSON state names to our data
    # The GeoJSON uses 'name' property for state names
    geojson_name_mapping = {
        'Aguascalientes': 'AG', 'Baja California': 'BC', 'Baja California Sur': 'BS',
        'Campeche': 'CM', 'Chiapas': 'CS', 'Chihuahua': 'CH', 'Coahuila de Zaragoza': 'CO',
        'Coahuila': 'CO', 'Colima': 'CL', 'Durango': 'DG', 'Guanajuato': 'GT',
        'Guerrero': 'GR', 'Hidalgo': 'HG', 'Jalisco': 'JA', 'México': 'MX',
        'Mexico': 'MX', 'Estado de México': 'MX', 'Michoacán de Ocampo': 'MI',
        'Michoacán': 'MI', 'Morelos': 'MO', 'Nayarit': 'NA', 'Nuevo León': 'NL',
        'Oaxaca': 'OA', 'Puebla': 'PU', 'Querétaro': 'QE', 'Quintana Roo': 'QR',
        'San Luis Potosí': 'SL', 'Sinaloa': 'SI', 'Sonora': 'SO', 'Tabasco': 'TB',
        'Tamaulipas': 'TM', 'Tlaxcala': 'TL', 'Veracruz de Ignacio de la Llave': 'VE',
        'Veracruz': 'VE', 'Yucatán': 'YU', 'Zacatecas': 'ZA',
        'Ciudad de México': 'DF', 'Distrito Federal': 'DF'
    }
    
    # Add state code to GeoJSON features for matching
    for feature in mexico_geojson['features']:
        geojson_name = feature['properties'].get('name', '')
        feature['properties']['state_code'] = geojson_name_mapping.get(geojson_name, geojson_name)
    
    # Create the choropleth map
    fig = go.Figure(go.Choropleth(
        geojson=mexico_geojson,
        locations=state_data[state_col],
        z=state_data['value'],
        featureidkey="properties.state_code",
        colorscale=color_scale,
        colorbar=dict(
            title=dict(text=value_name, font=dict(color="#000000")),
            tickfont=dict(color="#000000")
        ),
        hovertemplate="<b>%{customdata[0]}</b><br>" + value_name + ": %{z}<extra></extra>",
        customdata=state_data[['state_name']].values,
        marker_line_color='white',
        marker_line_width=1
    ))
    
    # Update layout for clean white background
    fig.update_layout(
        title=dict(
            text=f"Mexican States - {value_name}",
            x=0.5,
            xanchor="center",
            font=dict(size=16, color="#003366")
        ),
        geo=dict(
            scope='north america',
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#CCCCCC",
            showland=True,
            landcolor="#FFFFFF",
            showocean=True,
            oceancolor="#FFFFFF",
            showlakes=False,
            showcountries=True,
            countrycolor="#CCCCCC",
            fitbounds="locations",
            bgcolor="#FFFFFF"
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=400,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    return fig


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
            "title": {"text": "Monthly Churn Rate Trend", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Churn Rate (%)"},
            "series": [{"type": "line", "data": []}]
        }
    
    # Ensure month is datetime
    if monthly_churn_df['month'].dtype != 'datetime64[ns]':
        monthly_churn_df['month'] = pd.to_datetime(monthly_churn_df['month'])
    
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn_df['month']]
    churn_rates = monthly_churn_df['churn_rate_pct'].round(2).tolist()
    
    # Calculate trend direction for each point
    # Red (#e63946) for increase, Green (#2a9d8f) for decrease
    data_with_colors = []
    for i, rate in enumerate(churn_rates):
        if i == 0:
            color = "#e63946"  # First point - default red
        else:
            if rate > churn_rates[i-1]:
                color = "#e63946"  # Red - bad (churn increased)
            else:
                color = "#2a9d8f"  # Green - good (churn decreased)
        
        data_with_colors.append({
            "value": rate,
            "itemStyle": {"color": color, "borderColor": "#FFFFFF", "borderWidth": 2}
        })
    
    # Determine overall trend color for line (based on last change)
    if len(churn_rates) >= 2:
        overall_trend_up = churn_rates[-1] > churn_rates[-2]
        line_color = "#e63946" if overall_trend_up else "#2a9d8f"
        area_color_start = "rgba(230, 57, 70, 0.25)" if overall_trend_up else "rgba(42, 157, 143, 0.25)"
        area_color_end = "rgba(230, 57, 70, 0.02)" if overall_trend_up else "rgba(42, 157, 143, 0.02)"
    else:
        line_color = "#e63946"
        area_color_start = "rgba(230, 57, 70, 0.25)"
        area_color_end = "rgba(230, 57, 70, 0.02)"
    
    return {
        "backgroundColor": "#FFFFFF",
        "title": {
            "text": "Monthly Churn Rate Trend",
            "left": "center",
            "top": 10,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "600",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "rgba(255, 255, 255, 0.95)",
            "borderColor": "#e0e0e0",
            "borderWidth": 1,
            "textStyle": {"color": "#333"},
            "formatter": "<b>{b}</b><br/>Churn Rate: <b>{c}%</b>"
        },
        "xAxis": {
            "type": "category",
            "data": months,
            "axisLabel": {
                "rotate": 45,
                "color": "#666",
                "fontSize": 11
            },
            "axisLine": {"lineStyle": {"color": "#e0e0e0"}},
            "axisTick": {"show": False}
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "nameTextStyle": {"color": "#666", "fontSize": 11},
            "axisLabel": {
                "formatter": "{value}%",
                "color": "#666",
                "fontSize": 11
            },
            "axisLine": {"show": False},
            "splitLine": {"lineStyle": {"color": "#f0f0f0", "type": "dashed"}}
        },
        "series": [{
            "name": "Churn Rate",
            "type": "line",
            "data": data_with_colors,
            "smooth": False,
            "symbol": "circle",
            "symbolSize": 8,
            "lineStyle": {
                "width": 3,
                "color": line_color
            },
            "areaStyle": {
                "color": {
                    "type": "linear",
                    "x": 0, "y": 0, "x2": 0, "y2": 1,
                    "colorStops": [
                        {"offset": 0, "color": area_color_start},
                        {"offset": 1, "color": area_color_end}
                    ]
                }
            }
        }],
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "18%",
            "top": "60"
        }
    }


def plot_monthly_churn_with_ml_prediction(
    monthly_churn_df: pd.DataFrame,
    user_df: pd.DataFrame,
    debug: bool = False
) -> Dict:
    """
    Plot monthly churn rate % trend with one predicted month from ML model.
    
    Args:
        monthly_churn_df: Pre-processed monthly churn DataFrame
        user_df: User DataFrame with ML predictions (xgb_probability/churn_probability columns)
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart with historical + predicted month
    """
    if len(monthly_churn_df) == 0:
        return {
            "title": {"text": "Monthly Churn Rate with ML Prediction", "left": "center", "textStyle": {"color": "#003366"}},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Churn Rate (%)"},
            "series": [{"type": "line", "data": []}]
        }
    
    # Ensure month is datetime
    if monthly_churn_df['month'].dtype != 'datetime64[ns]':
        monthly_churn_df['month'] = pd.to_datetime(monthly_churn_df['month'])
    
    # Get last month from historical data
    last_month = monthly_churn_df['month'].max()
    
    # Calculate next month (predicted month)
    next_month = last_month + pd.DateOffset(months=1)
    
    # Calculate predicted churn rate from ML model
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in user_df.columns else 'churn_probability'
    
    if prob_col not in user_df.columns:
        # If predictions not available, return historical only
        if debug:
            print(f"[DEBUG] ML predictions not available. Showing historical data only.")
        return plot_monthly_churn_increase_from_preprocessed(monthly_churn_df, debug)
    
    # Calculate predicted churn rate: average probability × 100
    # Convert to Python float to avoid JSON serialization issues with numpy float32
    predicted_churn_rate = float(user_df[prob_col].mean() * 100)
    
    if debug:
        print(f"[DEBUG] Last historical month: {last_month}")
        print(f"[DEBUG] Predicted month: {next_month}")
        print(f"[DEBUG] Predicted churn rate: {predicted_churn_rate:.2f}%")
    
    # Prepare historical data
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn_df['month']]
    # Convert to Python floats to avoid JSON serialization issues
    churn_rates = [float(rate) for rate in monthly_churn_df['churn_rate_pct'].round(2).tolist()]
    
    # Calculate changes if not present
    if 'change' not in monthly_churn_df.columns:
        monthly_churn_df['change'] = monthly_churn_df['churn_rate_pct'].diff()
    changes = [float(change) if pd.notna(change) else change for change in monthly_churn_df['change'].round(2).tolist()]
    
    # Add predicted month to data
    all_months = months + [str(next_month.strftime('%Y-%m'))]
    
    # Create data with individual colors: red for increase, green for decrease
    data_with_colors = []
    for i, rate in enumerate(churn_rates):
        if i == 0:
            color = "#E74C3C"  # First point - default red
        else:
            if rate > churn_rates[i-1]:
                color = "#E74C3C"  # Red - churn increased (bad)
            else:
                color = "#2a9d8f"  # Green - churn decreased (good)
        
        data_with_colors.append({
            "value": rate,
            "itemStyle": {"color": color}
        })
    
    # Add predicted point with blue color and diamond shape
    data_with_colors.append({
        "value": float(round(predicted_churn_rate, 2)),
        "itemStyle": {"color": "#003366"},
        "symbol": "diamond",
        "symbolSize": 12
    })
    
    return {
        "backgroundColor": "#FFFFFF",
        "title": {
            "text": "Monthly Churn Rate with ML Prediction",
            "left": "center",
            "top": 10,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "600",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "rgba(255, 255, 255, 0.95)",
            "borderColor": "#e0e0e0",
            "borderWidth": 1,
            "textStyle": {"color": "#333"},
            "formatter": "<b>{b}</b><br/>Churn Rate: <b>{c}%</b>"
        },
        "xAxis": {
            "type": "category",
            "data": all_months,
            "axisLabel": {
                "rotate": 45,
                "color": "#666",
                "fontSize": 11
            },
            "axisLine": {"lineStyle": {"color": "#e0e0e0"}},
            "axisTick": {"show": False}
        },
        "yAxis": {
            "type": "value",
            "name": "Churn Rate (%)",
            "nameTextStyle": {"color": "#666", "fontSize": 11},
            "axisLabel": {
                "formatter": "{value}%",
                "color": "#666",
                "fontSize": 11
            },
            "axisLine": {"show": False},
            "splitLine": {"lineStyle": {"color": "#f0f0f0", "type": "dashed"}}
        },
        "series": [{
            "name": "Churn Rate",
            "type": "line",
            "data": data_with_colors,
            "smooth": False,
            "symbol": "circle",
            "symbolSize": 8,
            "itemStyle": {"color": "#E74C3C"},
            "lineStyle": {"width": 3, "color": "#E74C3C"},
            "areaStyle": {
                "color": {
                    "type": "linear",
                    "x": 0, "y": 0, "x2": 0, "y2": 1,
                    "colorStops": [
                        {"offset": 0, "color": "rgba(231, 76, 60, 0.25)"},
                        {"offset": 1, "color": "rgba(231, 76, 60, 0.02)"}
                    ]
                }
            }
        }],
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "18%",
            "top": "60"
        }
    }


def plot_total_users_tendency_with_strategies(
    monthly_churn: pd.DataFrame,
    strategies: Optional[List[Dict]] = None,
    future_months: int = 6,
    debug: bool = False
) -> Dict:
    """
    Plot monthly churned users count with strategy predictions.
    
    Shows the number of users who churned each month and predicts future churn counts.
    Strategies reduce the churned user count by their percentage.
    
    Args:
        monthly_churn: Pre-processed monthly churn DataFrame with 'month', 'churned_users', 'total_users', 'churn_rate_pct' columns
        strategies: List of strategy dicts with 'name' and 'reduction_pct' (default: None)
        future_months: Number of future months to predict (default: 6)
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart with historical churned users + strategy predictions
    """
    if monthly_churn is None or len(monthly_churn) == 0:
        return {
            "title": {"text": "Monthly Churned Users", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Churned Users"},
            "series": []
        }
    
    # Ensure month is datetime
    if monthly_churn['month'].dtype != 'datetime64[ns]':
        monthly_churn['month'] = pd.to_datetime(monthly_churn['month'])
    
    # Prepare historical data - use churned_users instead of total_users
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn['month']]
    churned_users = [int(users) for users in monthly_churn['churned_users'].tolist()]
    
    # Calculate average churned users trend from last 3 months
    if len(churned_users) >= 2:
        # Calculate month-over-month changes in churned users
        changes = []
        for i in range(1, len(churned_users)):
            if churned_users[i-1] > 0:
                change_pct = ((churned_users[i] - churned_users[i-1]) / churned_users[i-1]) * 100
                changes.append(change_pct)
        
        # Use last 3 months average trend
        recent_changes = changes[-3:] if len(changes) >= 3 else changes
        avg_churn_trend_pct = float(sum(recent_changes) / len(recent_changes)) if recent_changes else 0.0
    else:
        avg_churn_trend_pct = 0.0
    
    if debug:
        print(f"[DEBUG] Average churned users trend: {avg_churn_trend_pct:.2f}%")
        print(f"[DEBUG] Last month churned users: {churned_users[-1]}")
    
    # Get last month's data
    last_month = monthly_churn['month'].max()
    last_churned_users = churned_users[-1]
    
    # Generate future month labels
    future_month_labels = []
    for i in range(1, future_months + 1):
        next_month = last_month + pd.DateOffset(months=i)
        future_month_labels.append(str(next_month.strftime('%Y-%m')))
    
    all_months = months + future_month_labels
    
    # Calculate baseline predictions (without strategies)
    # Project churned user counts based on trend
    baseline_predictions = []
    current_churned = last_churned_users
    
    for i in range(future_months):
        # Apply trend with dampening to prevent unrealistic compounding
        change = current_churned * (avg_churn_trend_pct / 100) * 0.5  # Dampen by 50%
        # Cap maximum change per month
        change = max(-current_churned * 0.3, min(change, current_churned * 0.3))
        predicted_churned = current_churned + change
        predicted_churned = max(0, predicted_churned)  # Can't be negative
        
        baseline_predictions.append(int(predicted_churned))
        current_churned = predicted_churned
    
    # Historical series (solid line, sharp, no balloons)
    historical_series = {
        "name": "Historical",
        "type": "line",
        "data": churned_users,
        "itemStyle": {"color": "#003366"},  # Navy blue
        "lineStyle": {"width": 2, "type": "solid"},
        "smooth": False,
        "symbol": "circle",
        "symbolSize": 6
    }
    
    # Baseline prediction series (dotted line, red - shows what happens without intervention)
    baseline_prediction_series = {
        "name": "Predicted Baseline",
        "type": "line",
        "data": [None] * (len(months) - 1) + [last_churned_users] + baseline_predictions,
        "itemStyle": {"color": "#E74C3C"},  # Red
        "lineStyle": {"width": 2, "type": "dotted"},
        "symbol": "circle",
        "symbolSize": 5
    }
    
    # Default strategies if none provided
    if strategies is None:
        strategies = []
    
    # Calculate COMBINED strategy effect (single line that accumulates all selected strategies)
    # Sum up all strategy reduction percentages
    total_reduction_pct = sum(s['reduction_pct'] for s in strategies)
    
    strategy_series = []
    if total_reduction_pct > 0:
        # Calculate combined strategy predictions
        strategy_predictions = []
        current_churned = last_churned_users
        
        for i in range(future_months):
            # Apply same trend as baseline
            change = current_churned * (avg_churn_trend_pct / 100) * 0.5
            change = max(-current_churned * 0.3, min(change, current_churned * 0.3))
            predicted_churned = current_churned + change
            
            # Apply combined strategy reduction
            reduced_churned = predicted_churned * (1 - total_reduction_pct / 100)
            reduced_churned = max(0, reduced_churned)
            
            strategy_predictions.append(int(reduced_churned))
            current_churned = reduced_churned
        
        # Single combined strategy line (green, dashed)
        strategy_series.append({
            "name": "With Strategy",
            "type": "line",
            "data": [None] * (len(months) - 1) + [last_churned_users] + strategy_predictions,
            "itemStyle": {"color": "#27AE60"},  # Green
            "lineStyle": {"width": 2, "type": "dashed"},
            "symbol": "circle",
            "symbolSize": 5
        })
    
    # Combine all series
    all_series = [historical_series]
    if len(strategies) > 0:
        all_series.append(baseline_prediction_series)
        all_series.extend(strategy_series)
    
    # Build legend
    legend_data = ["Historical"]
    if len(strategies) > 0:
        legend_data.append("Predicted Baseline")
        if strategy_series:
            legend_data.append("With Strategy")
    
    return {
        "backgroundColor": "#FFFFFF",
        "title": {
            "text": "Monthly Churned Users",
            "left": "center",
            "top": 10,
            "textStyle": {"fontSize": 15, "fontWeight": "600", "color": "#003366"}
        },
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": "rgba(255, 255, 255, 0.95)",
            "borderColor": "#e0e0e0",
            "borderWidth": 1,
            "textStyle": {"color": "#333"},
            "formatter": "{b}<br/>{a}: <b>{c}</b> users"
        },
        "legend": {
            "data": legend_data,
            "top": "12%",
            "textStyle": {"fontSize": 11, "color": "#666"}
        },
        "xAxis": {
            "type": "category",
            "data": all_months,
            "axisLabel": {"rotate": 45, "color": "#666", "fontSize": 11},
            "axisLine": {"lineStyle": {"color": "#e0e0e0"}},
            "axisTick": {"show": False},
            "boundaryGap": False
        },
        "yAxis": {
            "type": "value",
            "name": "Churned Users",
            "nameTextStyle": {"color": "#666", "fontSize": 11},
            "axisLabel": {"formatter": "{value}", "color": "#666", "fontSize": 11},
            "axisLine": {"show": False},
            "splitLine": {"lineStyle": {"color": "#f0f0f0", "type": "dashed"}}
        },
        "series": all_series,
        "grid": {"left": "8%", "right": "5%", "bottom": "18%", "top": "18%", "containLabel": True}
    }


def attribute_churn_to_feature(churned_df: pd.DataFrame, all_df: pd.DataFrame, pred_col: str) -> pd.Series:
    """
    Attribute each churned user to a primary feature using extreme value method.
    
    Vectorized implementation that calculates risk scores for all users at once.
    
    Args:
        churned_df: DataFrame with only churned users (pred_col == 1)
        all_df: DataFrame with all users (for population baseline)
        pred_col: Column name for predictions
        
    Returns:
        Series with 'primary_feature' for each churned user
    """
    if len(churned_df) == 0:
        return pd.Series(dtype=str, index=churned_df.index)
    
    # Validate prediction column exists
    if pred_col not in all_df.columns:
        # Return all Unknown if prediction column missing
        return pd.Series('Unknown', index=churned_df.index)
    
    # Handle boolean/integer/float predictions
    try:
        if all_df[pred_col].dtype == bool:
            churned_all = all_df[pred_col] == True
        elif all_df[pred_col].dtype in [int, 'int64', 'int32', 'int16', 'int8']:
            churned_all = (all_df[pred_col] == 1) | (all_df[pred_col] == True)
        elif all_df[pred_col].dtype in [float, 'float64', 'float32']:
            churned_all = (all_df[pred_col] == 1.0) | (all_df[pred_col] == 1) | (all_df[pred_col] == True)
        else:
            # Try all possibilities for unknown types
            churned_all = (all_df[pred_col] == 1) | (all_df[pred_col] == True) | (all_df[pred_col] == 1.0)
    except Exception:
        # Fallback to simple check
        churned_all = (all_df[pred_col] == 1) | (all_df[pred_col] == True)
    
    # Calculate population baseline
    overall_churn_rate = churned_all.sum() / len(all_df) if len(all_df) > 0 else 0
    
    # Initialize risk score DataFrame
    risk_scores_df = pd.DataFrame(index=churned_df.index)
    priority_order = ['Tier', 'Transaction Amount', 'Transaction Count', 'User Type', 'State']
    
    # 1. Tier (share_tier) - categorical
    if 'share_tier' in churned_df.columns and 'share_tier' in all_df.columns:
        # Calculate churn rates per tier
        tier_stats = all_df.groupby('share_tier').agg({
            pred_col: lambda x: ((x == 1) | (x == True)).sum() if x.dtype != bool else x.sum()
        }).join(
            all_df.groupby('share_tier').size().rename('total')
        )
        tier_stats['churn_rate'] = tier_stats[pred_col] / tier_stats['total']
        tier_stats['risk_ratio'] = tier_stats['churn_rate'] / overall_churn_rate if overall_churn_rate > 0 else 0
        
        # Map to churned users
        risk_scores_df['Tier'] = churned_df['share_tier'].map(tier_stats['risk_ratio']).fillna(0)
    
    # 2. User Type (usertype) - categorical
    if 'usertype' in churned_df.columns and 'usertype' in all_df.columns:
        # Calculate churn rates per user type
        utype_stats = all_df.groupby('usertype').agg({
            pred_col: lambda x: ((x == 1) | (x == True)).sum() if x.dtype != bool else x.sum()
        }).join(
            all_df.groupby('usertype').size().rename('total')
        )
        utype_stats['churn_rate'] = utype_stats[pred_col] / utype_stats['total']
        utype_stats['risk_ratio'] = utype_stats['churn_rate'] / overall_churn_rate if overall_churn_rate > 0 else 0
        
        # Map to churned users
        risk_scores_df['User Type'] = churned_df['usertype'].map(utype_stats['risk_ratio']).fillna(0)
    
    # 3. State - categorical
    if 'state' in churned_df.columns and 'state' in all_df.columns:
        # Calculate churn rates per state
        state_stats = all_df.groupby('state').agg({
            pred_col: lambda x: ((x == 1) | (x == True)).sum() if x.dtype != bool else x.sum()
        }).join(
            all_df.groupby('state').size().rename('total')
        )
        state_stats['churn_rate'] = state_stats[pred_col] / state_stats['total']
        state_stats['risk_ratio'] = state_stats['churn_rate'] / overall_churn_rate if overall_churn_rate > 0 else 0
        
        # Map to churned users
        risk_scores_df['State'] = churned_df['state'].map(state_stats['risk_ratio']).fillna(0)
    
    # 4. Transaction Amount (total_amount) - numeric
    if 'total_amount' in churned_df.columns and 'total_amount' in all_df.columns:
        try:
            # Check for valid numeric data
            amount_valid = pd.to_numeric(all_df['total_amount'], errors='coerce').notna()
            if amount_valid.sum() > 0:
                amount_mean = pd.to_numeric(all_df['total_amount'], errors='coerce').mean()
                amount_std = pd.to_numeric(all_df['total_amount'], errors='coerce').std()
                
                if pd.notna(amount_std) and amount_std > 0:
                    # Vectorized z-score calculation
                    churned_amounts = pd.to_numeric(churned_df['total_amount'], errors='coerce')
                    z_scores = (churned_amounts - amount_mean) / amount_std
                    # Lower amounts are more risky (negative z-score gets higher weight)
                    risk_scores_df['Transaction Amount'] = z_scores.abs().where(z_scores < 0, z_scores * 0.5).fillna(0)
                else:
                    # Calculate percentile-based risk
                    amount_valid_all = pd.to_numeric(all_df['total_amount'], errors='coerce')
                    amount_percentiles = churned_df['total_amount'].apply(
                        lambda x: (amount_valid_all <= pd.to_numeric(x, errors='coerce')).sum() / len(all_df) * 100
                    )
                    risk_scores_df['Transaction Amount'] = (100 - amount_percentiles).where(amount_percentiles < 50, (100 - amount_percentiles) * 0.5).fillna(0)
            else:
                risk_scores_df['Transaction Amount'] = 0
        except Exception:
            risk_scores_df['Transaction Amount'] = 0
    
    # 5. Transaction Count (total_trx) - numeric
    if 'total_trx' in churned_df.columns and 'total_trx' in all_df.columns:
        try:
            # Check for valid numeric data
            trx_valid = pd.to_numeric(all_df['total_trx'], errors='coerce').notna()
            if trx_valid.sum() > 0:
                trx_mean = pd.to_numeric(all_df['total_trx'], errors='coerce').mean()
                trx_std = pd.to_numeric(all_df['total_trx'], errors='coerce').std()
                
                if pd.notna(trx_std) and trx_std > 0:
                    # Vectorized z-score calculation
                    churned_trx = pd.to_numeric(churned_df['total_trx'], errors='coerce')
                    z_scores = (churned_trx - trx_mean) / trx_std
                    # Lower counts are more risky (negative z-score gets higher weight)
                    risk_scores_df['Transaction Count'] = z_scores.abs().where(z_scores < 0, z_scores * 0.5).fillna(0)
                else:
                    # Calculate percentile-based risk
                    trx_valid_all = pd.to_numeric(all_df['total_trx'], errors='coerce')
                    trx_percentiles = churned_df['total_trx'].apply(
                        lambda x: (trx_valid_all <= pd.to_numeric(x, errors='coerce')).sum() / len(all_df) * 100
                    )
                    risk_scores_df['Transaction Count'] = (100 - trx_percentiles).where(trx_percentiles < 50, (100 - trx_percentiles) * 0.5).fillna(0)
            else:
                risk_scores_df['Transaction Count'] = 0
        except Exception:
            risk_scores_df['Transaction Count'] = 0
    
    # Fill missing columns with 0
    for feature in priority_order:
        if feature not in risk_scores_df.columns:
            risk_scores_df[feature] = 0
    
    # Assign to feature with highest risk score, using priority order for ties
    def assign_primary_feature(row):
        # Get non-zero scores
        non_zero = row[row > 0]
        if len(non_zero) == 0:
            return 'Unknown'
        
        # Find max score
        max_score = non_zero.max()
        max_features = non_zero[non_zero == max_score].index.tolist()
        
        # If tie, use priority order
        for feature in priority_order:
            if feature in max_features:
                return feature
        
        # Fallback to first max feature
        return max_features[0]
    
    attributions = risk_scores_df.apply(assign_primary_feature, axis=1)
    
    return attributions


def plot_churn_cause_analysis(churned_df: pd.DataFrame, debug: bool = False) -> Dict:
    """
    Plot churn cause analysis showing attribution of churned users to primary features.
    
    Uses extreme value method to attribute each churned user to one primary feature
    (Tier, User Type, State, Transaction Amount, Transaction Count).
    
    Args:
        churned_df: DataFrame with churned users and 'primary_feature' column
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for bar chart
    """
    if len(churned_df) == 0:
        return {
            "title": {"text": "Churn Cause Analysis - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Count of Churned Users"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
        }
    
    if 'primary_feature' not in churned_df.columns:
        return {
            "title": {"text": "Churn Cause Analysis - Missing Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Count of Churned Users"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
        }
    
    # Count attributions by feature
    try:
        feature_counts = churned_df['primary_feature'].value_counts()
        
        if debug:
            print(f"[DEBUG] Churn cause analysis: {len(churned_df)} churned users")
            print(f"[DEBUG] Feature attributions: {dict(feature_counts)}")
            print(f"[DEBUG] Unique features: {list(feature_counts.index)}")
    except Exception as e:
        if debug:
            print(f"[DEBUG] Error counting features: {str(e)}")
        return {
            "title": {"text": "Churn Cause Analysis - Error", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Count of Churned Users"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
        }
    
    # Define feature order
    feature_order = ['Tier', 'Transaction Amount', 'Transaction Count', 'User Type', 'State']
    features = [f for f in feature_order if f in feature_counts.index]
    # Add any remaining features not in order
    for f in feature_counts.index:
        if f not in features:
            features.append(f)
    
    if len(features) == 0:
        return {
            "title": {"text": "Churn Cause Analysis - No Features", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Count of Churned Users"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
        }
    
    counts = [int(feature_counts.get(f, 0)) for f in features]
    
    # Calculate percentages
    total = sum(counts) if counts else 0
    percentages = [(float(c) / total * 100) if total > 0 else 0.0 for c in counts]
    
    # Create data with labels as strings (ECharts-compatible)
    bar_data = []
    for i, (count, pct) in enumerate(zip(counts, percentages)):
        bar_data.append({
            "value": int(count),
            "label": {
                "show": True,
                "position": "top",
                "formatter": f"{int(count)}\n({pct:.1f}%)"
            }
        })
    
    options = {
        "title": {
            "text": "Churn Cause Analysis",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{b}<br/>Count: {c}"
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "40",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": features,
            "axisLabel": {
                "rotate": 30,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "Churned Users",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": [{
            "name": "Count",
            "type": "bar",
            "data": bar_data,
            "itemStyle": {
                "color": "#E74C3C",
                "borderRadius": [4, 4, 0, 0]
            },
            "barWidth": "50%"
        }],
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_risk_level_distribution(df: pd.DataFrame, debug: bool = False) -> Dict:
    """
    Plot risk level distribution showing counts of Low/Medium/High risk users.
    
    Args:
        df: DataFrame with user data and xgb_probability/churn_probability column
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for bar chart
    """
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    if prob_col not in df.columns:
        return {
            "title": {"text": "Risk Level Distribution - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "8%", "right": "5%", "bottom": "12%", "top": "40", "containLabel": True}
        }
    
    # Categorize risk levels
    risk_bins = [0, 0.3, 0.6, 1.0]
    risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
    
    df['risk_level'] = pd.cut(
        df[prob_col],
        bins=risk_bins,
        labels=risk_labels,
        include_lowest=True
    )
    
    # Count by risk level
    risk_counts = df['risk_level'].value_counts().reindex(risk_labels).fillna(0).astype(int)
    total = risk_counts.sum()
    
    if debug:
        print(f"[DEBUG] Risk level distribution: {dict(risk_counts)}")
    
    # Create bar data with labels
    bar_data = []
    colors = ['#27AE60', '#F39C12', '#E74C3C']  # Green, Orange, Red
    
    for i, (level, count) in enumerate(risk_counts.items()):
        pct = (count / total * 100) if total > 0 else 0
        bar_data.append({
            "value": int(count),
            "itemStyle": {"color": colors[i]},
            "label": {
                "show": True,
                "position": "top",
                "formatter": f"{int(count):,}\n({pct:.1f}%)"
            }
        })
    
    options = {
        "title": {
            "text": "Risk Level Distribution",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{b}<br/>Count: {c}"
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "40",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": risk_labels,
            "axisLabel": {
                "rotate": 0,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": [{
            "name": "Count",
            "type": "bar",
            "data": bar_data,
            "barWidth": "50%",
            "itemStyle": {
                "borderRadius": [8, 8, 0, 0]
            }
        }],
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_tier_distribution(df: pd.DataFrame, debug: bool = False) -> Dict:
    """
    Plot tier distribution showing counts of users by share_tier.
    
    Args:
        df: DataFrame with user data and share_tier column
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for bar chart
    """
    if 'share_tier' not in df.columns:
        return {
            "title": {"text": "Tier Distribution - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [{"type": "bar", "data": []}],
            "grid": {"left": "8%", "right": "5%", "bottom": "12%", "top": "40", "containLabel": True}
        }
    
    # Count by tier
    tier_counts = df['share_tier'].value_counts().sort_index()
    total = tier_counts.sum()
    
    if debug:
        print(f"[DEBUG] Tier distribution: {dict(tier_counts)}")
    
    # Define colors for tiers (gradient from light to dark blue)
    tier_colors = {
        'Tier 1': '#1a5276',  # Dark blue
        'Tier 2': '#2874a6',
        'Tier 3': '#3498db',
        'Tier 4': '#5dade2',
        'Tier 5': '#85c1e9',  # Light blue
    }
    
    # Create bar data with labels
    bar_data = []
    tier_labels = tier_counts.index.tolist()
    
    for tier in tier_labels:
        count = tier_counts[tier]
        pct = (count / total * 100) if total > 0 else 0
        color = tier_colors.get(tier, '#3498DB')  # Default blue if tier not in map
        bar_data.append({
            "value": int(count),
            "itemStyle": {"color": color},
            "label": {
                "show": True,
                "position": "top",
                "formatter": f"{int(count):,}\n({pct:.1f}%)"
            }
        })
    
    options = {
        "title": {
            "text": "Tier Distribution",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{b}<br/>Count: {c}"
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "40",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": tier_labels,
            "axisLabel": {
                "rotate": 0,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": [{
            "name": "Count",
            "type": "bar",
            "data": bar_data,
            "barWidth": "50%",
            "itemStyle": {
                "borderRadius": [8, 8, 0, 0]
            }
        }],
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_age_by_risk_distribution(df: pd.DataFrame, group_by: str = "risk", debug: bool = False) -> Dict:
    """
    Plot age group distribution segmented by risk level or tier (grouped bar chart).
    
    Args:
        df: DataFrame with user data, age column, and xgb_probability/churn_probability
        group_by: "risk" for risk levels, "tier" for tier distribution
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for grouped bar chart
    """
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # Detect age column
    age_col = None
    for col in ['age', 'edad', 'Age']:
        if col in df.columns:
            age_col = col
            break
    
    if age_col is None:
        return {
            "title": {"text": "Age Distribution - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [],
            "grid": {"left": "8%", "right": "5%", "bottom": "12%", "top": "60", "containLabel": True}
        }
    
    # Define age groups
    age_bins = [0, 25, 35, 45, 55, 65, 200]
    age_labels = ['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    
    # Categorize ages
    df['age_group'] = pd.cut(
        df[age_col],
        bins=age_bins,
        labels=age_labels,
        include_lowest=True
    )
    
    # Determine grouping based on group_by parameter
    if group_by == "tier" and 'share_tier' in df.columns:
        # Get actual tier labels from data
        group_labels = sorted(df['share_tier'].dropna().unique().tolist())
        group_col = 'share_tier'
        title_suffix = "Tier"
        # Dynamic colors for tiers (blue gradient)
        tier_color_palette = ['#1a5276', '#2874a6', '#3498db', '#5dade2', '#85c1e9', '#aed6f1']
        group_colors = {label: tier_color_palette[i % len(tier_color_palette)] for i, label in enumerate(group_labels)}
    else:
        # Risk level grouping
        risk_bins = [0, 0.3, 0.6, 1.0]
        group_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        df['risk_level'] = pd.cut(
            df[prob_col],
            bins=risk_bins,
            labels=group_labels,
            include_lowest=True
        )
        group_col = 'risk_level'
        title_suffix = "Risk Level"
        group_colors = {
            'Low Risk': '#27AE60',
            'Medium Risk': '#F39C12',
            'High Risk': '#E74C3C'
        }
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(df['age_group'], df[group_col])
    
    # Ensure all group labels are present
    for label in group_labels:
        if label not in cross_tab.columns:
            cross_tab[label] = 0
    cross_tab = cross_tab[group_labels]  # Reorder columns
    
    if debug:
        print(f"[DEBUG] Age by {title_suffix} cross-tab:\n{cross_tab}")
    
    # Create series for each group
    series = []
    for label in group_labels:
        series.append({
            "name": str(label),
            "type": "bar",
            "data": cross_tab[label].tolist(),
            "itemStyle": {
                "color": group_colors.get(label, '#666666'),
                "borderRadius": [4, 4, 0, 0]
            },
            "barGap": "10%"
        })
    
    options = {
        "title": {
            "text": f"Age Distribution by {title_suffix}",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"}
        },
        "legend": {
            "data": [str(l) for l in group_labels],
            "top": 30,
            "textStyle": {"fontSize": 10, "color": "#666"}
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "80",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": age_labels,
            "axisLabel": {
                "rotate": 0,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": series,
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_gender_by_risk_distribution(df: pd.DataFrame, group_by: str = "risk", debug: bool = False) -> Dict:
    """
    Plot gender distribution segmented by risk level or tier (grouped bar chart).
    
    Args:
        df: DataFrame with user data, gender column, and xgb_probability/churn_probability
        group_by: "risk" for risk levels, "tier" for tier distribution
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for grouped bar chart
    """
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # Detect gender column
    gender_col = None
    for col in ['gender', 'Gender', 'sexo', 'Sexo']:
        if col in df.columns:
            gender_col = col
            break
    
    if gender_col is None:
        return {
            "title": {"text": "Gender Distribution - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [],
            "grid": {"left": "8%", "right": "5%", "bottom": "12%", "top": "60", "containLabel": True}
        }
    
    # Normalize gender values
    df['gender_normalized'] = df[gender_col].str.lower().str.strip()
    df['gender_normalized'] = df['gender_normalized'].map(
        lambda x: 'Male' if x in ['male', 'm', 'masculino', 'hombre'] else 
                  ('Female' if x in ['female', 'f', 'femenino', 'mujer'] else 'Other')
    )
    gender_labels = ['Male', 'Female']
    
    # Determine grouping based on group_by parameter
    if group_by == "tier" and 'share_tier' in df.columns:
        # Get actual tier labels from data
        group_labels = sorted(df['share_tier'].dropna().unique().tolist())
        group_col = 'share_tier'
        title_suffix = "Tier"
        # Dynamic colors for tiers (blue gradient)
        tier_color_palette = ['#1a5276', '#2874a6', '#3498db', '#5dade2', '#85c1e9', '#aed6f1']
        group_colors = {label: tier_color_palette[i % len(tier_color_palette)] for i, label in enumerate(group_labels)}
    else:
        # Risk level grouping
        risk_bins = [0, 0.3, 0.6, 1.0]
        group_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        df['risk_level'] = pd.cut(
            df[prob_col],
            bins=risk_bins,
            labels=group_labels,
            include_lowest=True
        )
        group_col = 'risk_level'
        title_suffix = "Risk Level"
        group_colors = {
            'Low Risk': '#27AE60',
            'Medium Risk': '#F39C12',
            'High Risk': '#E74C3C'
        }
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(df['gender_normalized'], df[group_col])
    
    # Filter to just Male/Female
    cross_tab = cross_tab.reindex(gender_labels).fillna(0)
    
    # Ensure all group labels are present
    for label in group_labels:
        if label not in cross_tab.columns:
            cross_tab[label] = 0
    cross_tab = cross_tab[group_labels]
    
    if debug:
        print(f"[DEBUG] Gender by {title_suffix} cross-tab:\n{cross_tab}")
    
    # Create series for each group
    series = []
    for label in group_labels:
        series.append({
            "name": str(label),
            "type": "bar",
            "data": cross_tab[label].tolist(),
            "itemStyle": {
                "color": group_colors.get(label, '#666666'),
                "borderRadius": [4, 4, 0, 0]
            },
            "barGap": "10%"
        })
    
    options = {
        "title": {
            "text": f"Gender Distribution by {title_suffix}",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"}
        },
        "legend": {
            "data": [str(l) for l in group_labels],
            "top": 30,
            "textStyle": {"fontSize": 10, "color": "#666"}
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "80",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": gender_labels,
            "axisLabel": {
                "rotate": 0,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": series,
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_transaction_amount_by_risk_distribution(df: pd.DataFrame, group_by: str = "risk", debug: bool = False) -> Dict:
    """
    Plot transaction amount ranges segmented by risk level or tier (grouped bar chart).
    
    Args:
        df: DataFrame with user data, total_amount column, and xgb_probability/churn_probability
        group_by: "risk" for risk levels, "tier" for tier distribution
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for grouped bar chart
    """
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # Detect amount column
    amount_col = None
    for col in ['total_amount', 'Total_Amount', 'amount', 'monto_total']:
        if col in df.columns:
            amount_col = col
            break
    
    if amount_col is None:
        return {
            "title": {"text": "Transaction Amount Distribution - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [],
            "grid": {"left": "8%", "right": "5%", "bottom": "12%", "top": "60", "containLabel": True}
        }
    
    # Define amount ranges
    amount_bins = [0, 5000, 25000, 100000, float('inf')]
    amount_labels = ['$0-5K', '$5K-25K', '$25K-100K', '$100K+']
    
    df['amount_range'] = pd.cut(
        df[amount_col],
        bins=amount_bins,
        labels=amount_labels,
        include_lowest=True
    )
    
    # Determine grouping based on group_by parameter
    if group_by == "tier" and 'share_tier' in df.columns:
        # Get actual tier labels from data
        group_labels = sorted(df['share_tier'].dropna().unique().tolist())
        group_col = 'share_tier'
        title_suffix = "Tier"
        # Dynamic colors for tiers (blue gradient)
        tier_color_palette = ['#1a5276', '#2874a6', '#3498db', '#5dade2', '#85c1e9', '#aed6f1']
        group_colors = {label: tier_color_palette[i % len(tier_color_palette)] for i, label in enumerate(group_labels)}
    else:
        # Risk level grouping
        risk_bins = [0, 0.3, 0.6, 1.0]
        group_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        df['risk_level'] = pd.cut(
            df[prob_col],
            bins=risk_bins,
            labels=group_labels,
            include_lowest=True
        )
        group_col = 'risk_level'
        title_suffix = "Risk Level"
        group_colors = {
            'Low Risk': '#27AE60',
            'Medium Risk': '#F39C12',
            'High Risk': '#E74C3C'
        }
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(df['amount_range'], df[group_col])
    
    # Ensure all amount ranges are present
    cross_tab = cross_tab.reindex(amount_labels).fillna(0)
    
    # Ensure all group labels are present
    for label in group_labels:
        if label not in cross_tab.columns:
            cross_tab[label] = 0
    cross_tab = cross_tab[group_labels]
    
    if debug:
        print(f"[DEBUG] Transaction Amount by {title_suffix} cross-tab:\n{cross_tab}")
    
    # Create series for each group
    series = []
    for label in group_labels:
        series.append({
            "name": str(label),
            "type": "bar",
            "data": cross_tab[label].tolist(),
            "itemStyle": {
                "color": group_colors.get(label, '#666666'),
                "borderRadius": [4, 4, 0, 0]
            },
            "barGap": "10%"
        })
    
    options = {
        "title": {
            "text": f"Transaction Amount by {title_suffix}",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"}
        },
        "legend": {
            "data": [str(l) for l in group_labels],
            "top": 30,
            "textStyle": {"fontSize": 10, "color": "#666"}
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "12%",
            "top": "80",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": amount_labels,
            "axisLabel": {
                "rotate": 0,
                "fontSize": 11,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": series,
        "backgroundColor": "#FFFFFF"
    }
    
    return options


def plot_top_occupations_by_risk_distribution(df: pd.DataFrame, group_by: str = "risk", debug: bool = False) -> Dict:
    """
    Plot top 5 occupations segmented by risk level or tier (vertical grouped bar chart).
    
    Args:
        df: DataFrame with user data, occupation column, and xgb_probability/churn_probability
        group_by: "risk" for risk levels, "tier" for tier distribution
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for vertical grouped bar chart
    """
    # Detect probability column
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # Detect occupation column
    occupation_col = None
    for col in ['occupation', 'Occupation', 'ocupacion', 'Ocupacion']:
        if col in df.columns:
            occupation_col = col
            break
    
    if occupation_col is None:
        return {
            "title": {"text": "Top 5 Occupations - No Data", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "User Count"},
            "series": [],
            "grid": {"left": "8%", "right": "5%", "bottom": "25%", "top": "80", "containLabel": True}
        }
    
    # Get top 5 occupations by total count
    top_occupations = df[occupation_col].value_counts().head(5).index.tolist()
    
    # Filter to top 5 occupations
    df_top = df[df[occupation_col].isin(top_occupations)].copy()
    
    # Determine grouping based on group_by parameter
    if group_by == "tier" and 'share_tier' in df_top.columns:
        # Get actual tier labels from data
        group_labels = sorted(df_top['share_tier'].dropna().unique().tolist())
        group_col = 'share_tier'
        title_suffix = "Tier"
        # Dynamic colors for tiers (blue gradient)
        tier_color_palette = ['#1a5276', '#2874a6', '#3498db', '#5dade2', '#85c1e9', '#aed6f1']
        group_colors = {label: tier_color_palette[i % len(tier_color_palette)] for i, label in enumerate(group_labels)}
    else:
        # Risk level grouping
        risk_bins = [0, 0.3, 0.6, 1.0]
        group_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        df_top['risk_level'] = pd.cut(
            df_top[prob_col],
            bins=risk_bins,
            labels=group_labels,
            include_lowest=True
        )
        group_col = 'risk_level'
        title_suffix = "Risk Level"
        group_colors = {
            'Low Risk': '#27AE60',
            'Medium Risk': '#F39C12',
            'High Risk': '#E74C3C'
        }
    
    # Create cross-tabulation
    cross_tab = pd.crosstab(df_top[occupation_col], df_top[group_col])
    
    # Reindex to top 5 order
    cross_tab = cross_tab.reindex(top_occupations).fillna(0)
    
    # Ensure all group labels are present
    for label in group_labels:
        if label not in cross_tab.columns:
            cross_tab[label] = 0
    cross_tab = cross_tab[group_labels]
    
    if debug:
        print(f"[DEBUG] Top 5 Occupations by {title_suffix} cross-tab:\n{cross_tab}")
    
    # Create series for each group
    series = []
    for label in group_labels:
        series.append({
            "name": str(label),
            "type": "bar",
            "data": cross_tab[label].tolist(),
            "itemStyle": {
                "color": group_colors.get(label, '#666666'),
                "borderRadius": [4, 4, 0, 0]
            },
            "barGap": "10%"
        })
    
    options = {
        "title": {
            "text": f"Top 5 Occupations by {title_suffix}",
            "left": "center",
            "top": 5,
            "textStyle": {
                "fontSize": 15,
                "fontWeight": "bold",
                "color": "#003366"
            }
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"}
        },
        "legend": {
            "data": [str(l) for l in group_labels],
            "top": 30,
            "textStyle": {"fontSize": 10, "color": "#666"}
        },
        "grid": {
            "left": "8%",
            "right": "5%",
            "bottom": "25%",
            "top": "80",
            "containLabel": True
        },
        "xAxis": {
            "type": "category",
            "data": cross_tab.index.tolist(),
            "axisLabel": {
                "rotate": 25,
                "fontSize": 9,
                "color": "#333333",
                "interval": 0
            },
            "axisTick": {"alignWithLabel": True},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "yAxis": {
            "type": "value",
            "name": "User Count",
            "nameLocation": "middle",
            "nameGap": 50,
            "nameTextStyle": {"fontSize": 11, "color": "#666666"},
            "axisLabel": {"fontSize": 10, "color": "#666666"},
            "splitLine": {"lineStyle": {"color": "#F0F0F0"}},
            "axisLine": {"lineStyle": {"color": "#CCCCCC"}}
        },
        "series": series,
        "backgroundColor": "#FFFFFF"
    }
    
    return options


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
            "title": {"text": "Monthly Average Amount", "left": "center"},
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
                "title": {"text": "Monthly Average Amount", "left": "center"},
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
            "text": f"Monthly Average Amount (Avg Increase: {avg_increase:.2f}%)",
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
            "name": "Average Amount",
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
    
    Tries multiple sources in order:
    1. transaction_df['fechaf'] if available
    2. df date columns (first_transaction_date, last_transaction_date) if available
    3. Default range (last 12 months from today)
    
    Args:
        df: User DataFrame
        transaction_df: Transaction DataFrame
        
    Returns:
        Tuple of (min_date, max_date, has_transaction_data)
        - min_date: Minimum date available
        - max_date: Maximum date available
        - has_transaction_data: True if transaction data is available and will be used for filtering
    """
    has_transaction_data = False
    
    # Try transaction_df first (preferred source)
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


def render_button_selector(options: List[str], key: str, default_index: int = 0) -> str:
    """
    Render a horizontal button-based selector to replace st.radio.
    
    Args:
        options: List of option strings to display
        key: Session state key for storing selection
        default_index: Default selected option index
        
    Returns:
        Selected option string
    """
    # Initialize session state if not exists
    if key not in st.session_state:
        st.session_state[key] = default_index
    
    # Get current selection and handle type conversion
    current_value = st.session_state[key]
    
    # Convert to index if it's a string (from old st.radio implementation)
    if isinstance(current_value, str):
        # Try to find the string in options
        if current_value in options:
            current_index = options.index(current_value)
        else:
            # String not found, use default
            current_index = default_index
    elif isinstance(current_value, int):
        # It's already an int, validate range
        if 0 <= current_value < len(options):
            current_index = current_value
        else:
            # Out of range, use default
            current_index = default_index
    else:
        # Unknown type, use default
        current_index = default_index
    
    # Ensure current_index is valid and update session_state
    if current_index < 0 or current_index >= len(options):
        current_index = default_index
    
    # Always store as int in session_state
    st.session_state[key] = current_index
    
    # Simplified horizontal button layout with CSS flexbox centering
    selected_option = options[current_index]
    
    # Add comprehensive CSS for flexbox layout and button styling
    st.markdown(f"""
    <style>
    /* Center button container within parent using flexbox */
    .element-container:has(button[key*="_btn_"]) {{
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        justify-content: center !important;
        align-items: center !important;
        gap: 0.5rem !important;
        margin-top: 0.25rem !important;
        margin-bottom: 0 !important;
        width: 100% !important;
    }}
    
    /* Make Streamlit's button wrapper containers inline */
    .element-container:has(button[key*="_btn_"]) > div {{
        display: inline-block !important;
        margin: 0 !important;
        width: auto !important;
    }}
    
    /* Button styling - prevent all wrapping and size to content */
    button[key*="_btn_"],
    button[key*="_btn_"] > div,
    button[key*="_btn_"] > div > div,
    button[key*="_btn_"] > div > div > p,
    button[key*="_btn_"] > p,
    button[key*="_btn_"] > span,
    button[key*="_btn_"] * {{
        padding: 0.25rem 0.6rem !important;
        font-size: 0.7rem !important;
        min-height: auto !important;
        height: auto !important;
        line-height: 1.2 !important;
        white-space: nowrap !important;
        width: auto !important;
        max-width: fit-content !important;
        min-width: fit-content !important;
        flex-shrink: 0 !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
        word-wrap: normal !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }}
    </style>
    """, unsafe_allow_html=True)
    
    # Render buttons directly with CSS flexbox centering (no column wrapper)
    # Create columns for buttons to force horizontal layout
    if len(options) > 1:
        # Create pattern: [button, separator, button, separator, ...]
        col_ratios = []
        for i in range(len(options)):
            col_ratios.append(1)  # Button column
            if i < len(options) - 1:
                col_ratios.append(0.1)  # Separator column
        cols = st.columns(col_ratios)
    else:
        cols = st.columns([1])
    
    col_idx = 0
    for idx, option in enumerate(options):
        # Determine if this button is selected
        is_selected = (idx == current_index)
        button_key = f"{key}_btn_{idx}"
        
        # Add button-specific styling
        if is_selected:
            button_style = f"""
            <style>
            button[key="{button_key}"],
            button[key="{button_key}"] > div,
            button[key="{button_key}"] > div > div,
            button[key="{button_key}"] > div > div > p,
            button[key="{button_key}"] > p,
            button[key="{button_key}"] > span,
            button[key="{button_key}"] * {{
                background-color: rgba(0, 51, 102, 0.1) !important;
                color: #003366 !important;
                font-weight: 700 !important;
                border: 1px solid rgba(0, 51, 102, 0.3) !important;
                border-radius: 4px !important;
                white-space: nowrap !important;
                width: auto !important;
                max-width: fit-content !important;
            }}
            </style>
            """
        else:
            button_style = f"""
            <style>
            button[key="{button_key}"],
            button[key="{button_key}"] > div,
            button[key="{button_key}"] > div > div,
            button[key="{button_key}"] > div > div > p,
            button[key="{button_key}"] > p,
            button[key="{button_key}"] > span,
            button[key="{button_key}"] * {{
                background-color: #FFFFFF !important;
                color: #000000 !important;
                font-weight: 400 !important;
                border: 1px solid #E0E0E0 !important;
                border-radius: 4px !important;
                white-space: nowrap !important;
                width: auto !important;
                max-width: fit-content !important;
            }}
            button[key="{button_key}"]:hover,
            button[key="{button_key}"]:hover > div,
            button[key="{button_key}"]:hover > div > div,
            button[key="{button_key}"]:hover > div > div > p,
            button[key="{button_key}"]:hover > p,
            button[key="{button_key}"]:hover > span,
            button[key="{button_key}"]:hover * {{
                background-color: #000000 !important;
                color: #FFFFFF !important;
            }}
            </style>
            """
        
        # Render button in its column
        with cols[col_idx]:
            st.markdown(button_style, unsafe_allow_html=True)
            if st.button(option, key=button_key, use_container_width=False):
                st.session_state[key] = idx
                st.rerun()
        col_idx += 1
        
        # Add separator column (except after last button)
        if idx < len(options) - 1:
            with cols[col_idx]:
                st.markdown(
                    "<p style='color: #ccc; font-size: 0.9rem; margin: 0; text-align: center;'>|</p>",
                    unsafe_allow_html=True
                )
            col_idx += 1
    
    return selected_option


def render_dropdown_selector(options: List[str], key: str, default_index: int = 0) -> str:
    """
    Render a dropdown (selectbox) selector to replace button-based selectors.
    
    Args:
        options: List of option strings to display
        key: Session state key for storing selection
        default_index: Default selected option index
        
    Returns:
        Selected option string
    """
    # Initialize session state if not exists
    if key not in st.session_state:
        st.session_state[key] = default_index
    
    # Get current selection and handle type conversion
    current_value = st.session_state[key]
    
    # Convert to index if it's a string (from old st.radio implementation)
    if isinstance(current_value, str):
        # Try to find the string in options
        if current_value in options:
            current_index = options.index(current_value)
        else:
            # String not found, use default
            current_index = default_index
    elif isinstance(current_value, int):
        # It's already an int, validate range
        if 0 <= current_value < len(options):
            current_index = current_value
        else:
            # Out of range, use default
            current_index = default_index
    else:
        # Unknown type, use default
        current_index = default_index
    
    # Ensure current_index is valid and update session_state
    if current_index < 0 or current_index >= len(options):
        current_index = default_index
    
    # Add comprehensive CSS for dropdown styling - reduce spacing and size
    st.markdown(f"""
    <style>
    /* FASE 1: Eliminar todos los márgenes y padding del selectbox */
    .stSelectbox {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }}
    
    /* Eliminar márgenes del contenedor del selectbox */
    .element-container:has([data-baseweb="select"]) {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        text-align: left !important;
        display: block !important;
    }}
    
    /* Eliminar márgenes del label (aunque esté vacío) */
    .stSelectbox > label {{
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
        height: 0 !important;
        min-height: 0 !important;
        display: none !important; /* Ocultar label completamente ya que está vacío */
    }}
    
    /* FASE 2: Ancho del selectbox - compact width */
    .stSelectbox {{
        width: auto !important;
        max-width: 200px !important; /* Limit width for compact dropdowns */
        min-width: 120px !important;
    }}
    
    /* Asegurar que el contenedor también respete el ancho limitado */
    .element-container:has([data-baseweb="select"]) {{
        width: auto !important;
        max-width: 200px !important;
    }}
    
    /* FASE 3: Background color #FFFFFF - outer container only gets border */
    .stSelectbox [data-baseweb="select"] {{
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
        border: 1px solid #CCCCCC !important;
        border-radius: 4px !important;
    }}
    
    /* Force white background on ALL selectboxes - high specificity for all pages */
    .main .stSelectbox [data-baseweb="select"],
    .main [data-testid="stSelectbox"] [data-baseweb="select"],
    div[data-testid="column"] .stSelectbox [data-baseweb="select"],
    [data-testid="stVerticalBlock"] .stSelectbox [data-baseweb="select"],
    .element-container .stSelectbox [data-baseweb="select"] {{
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
        border: 1px solid #CCCCCC !important;
        border-radius: 4px !important;
    }}
    
    /* Inner elements - transparent, no extra borders */
    .stSelectbox [data-baseweb="select"] > div,
    .stSelectbox [data-baseweb="select"] > div > div {{
        background-color: transparent !important;
        background: transparent !important;
        border: none !important;
    }}
    
    /* Ensure dropdown value text is visible and black */
    .stSelectbox [data-baseweb="select"] *,
    .stSelectbox [data-baseweb="select"] span,
    .stSelectbox [data-baseweb="select"] input,
    .stSelectbox [data-baseweb="select"] div {{
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }}
    
    /* Dropdown arrow icon styling */
    .stSelectbox [data-baseweb="select"] svg {{
        fill: #000000 !important;
        color: #000000 !important;
    }}
    
    /* Dropdown menu options background when opened */
    div[role="listbox"],
    ul[role="listbox"],
    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    ul[data-baseweb="menu"],
    [data-baseweb="popover"] > div,
    [data-baseweb="popover"] ul,
    [data-baseweb="menu"] li,
    [data-baseweb="menu"] ul {{
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
    }}
    
    div[role="listbox"] *,
    ul[role="listbox"] *,
    div[data-baseweb="popover"] *,
    div[data-baseweb="menu"] *,
    ul[data-baseweb="menu"] *,
    [data-baseweb="menu"] li,
    [data-baseweb="menu"] li * {{
        color: #000000 !important;
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
    }}
    
    /* Menu item hover state */
    [data-baseweb="menu"] li:hover,
    [role="option"]:hover {{
        background-color: #E0E0E0 !important;
        background: #E0E0E0 !important;
    }}
    
    /* Reducir padding interno del selectbox - más compacto */
    .stSelectbox [data-baseweb="select"],
    .stSelectbox [data-baseweb="select"] > div {{
        padding-top: 0.1rem !important; /* Reducido de 0.15rem */
        padding-bottom: 0.1rem !important; /* Reducido de 0.15rem */
        padding-left: 0.3rem !important; /* Reducido de ~0.75rem */
        padding-right: 0.3rem !important; /* Reducido de ~0.75rem */
    }}
    
    /* Reducir tamaño de fuente y asegurar texto negro - más compacto */
    .stSelectbox,
    .stSelectbox [data-baseweb="select"],
    .stSelectbox [data-baseweb="select"] * {{
        font-size: 0.7rem !important; /* Reducido de 0.75rem */
        line-height: 1.1 !important; /* Reducido de 1.2 */
        color: #000000 !important; /* Texto negro explícito */
    }}
    
    /* Reducir altura del selectbox - más compacto */
    .stSelectbox [data-baseweb="select"],
    .stSelectbox [data-baseweb="select"] > div {{
        height: auto !important;
        min-height: 1.3rem !important; /* Reducido de 1.5rem */
        max-height: 1.8rem !important; /* Reducido de 2rem */
    }}
    
    /* Reducir tamaño del ícono del dropdown */
    .stSelectbox [data-baseweb="select"] svg {{
        width: 0.75rem !important;
        height: 0.75rem !important;
    }}
    
    /* DATE INPUT - Match selectbox aesthetic */
    .stDateInput > div > div {{
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
        border: 1px solid #CCCCCC !important;
        border-radius: 4px !important;
        padding: 0.1rem 0.3rem !important;
        height: auto !important;
        min-height: 2rem !important;
        max-height: 2.5rem !important;
    }}
    
    .stDateInput input {{
        background-color: #FFFFFF !important;
        background: #FFFFFF !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        border: none !important;
        font-size: 0.7rem !important;
        line-height: 1.1 !important;
        padding: 0.1rem !important;
    }}
    
    .stDateInput svg {{
        fill: #000000 !important;
        color: #000000 !important;
        width: 0.75rem !important;
        height: 0.75rem !important;
    }}
    
    /* Date input container - compact sizing and alignment */
    .stDateInput {{
        width: auto !important;
        max-width: 200px !important;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }}
    
    /* Hide date input label to match selectbox */
    .stDateInput > label {{
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    
    /* Align date input container with selectbox */
    .element-container:has(.stDateInput) {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }}
    
    /* ========== DATAFRAME STYLING - Light Theme ========== */
    /* Dataframe container */
    .stDataFrame,
    [data-testid="stDataFrame"],
    .stDataFrame [data-testid="stDataFrameResizable"] {{
        background-color: #FFFFFF !important;
    }}
    
    /* Dataframe header row */
    .stDataFrame thead th,
    [data-testid="stDataFrame"] thead th,
    .stDataFrame [data-testid="glideDataEditor"] [class*="header"],
    [data-testid="stDataFrameResizable"] th {{
        background-color: #F0F4F8 !important;
        color: #003366 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #003366 !important;
    }}
    
    /* Dataframe data cells */
    .stDataFrame tbody td,
    [data-testid="stDataFrame"] tbody td,
    .stDataFrame [data-testid="glideDataEditor"] [class*="cell"],
    [data-testid="stDataFrameResizable"] td {{
        background-color: #FFFFFF !important;
        color: #333333 !important;
    }}
    
    /* Alternating row colors */
    .stDataFrame tbody tr:nth-child(even) td,
    [data-testid="stDataFrame"] tbody tr:nth-child(even) td {{
        background-color: #F8F9FA !important;
    }}
    
    /* Row hover effect */
    .stDataFrame tbody tr:hover td,
    [data-testid="stDataFrame"] tbody tr:hover td {{
        background-color: #E8F4FD !important;
    }}
    
    /* Dataframe border */
    .stDataFrame,
    [data-testid="stDataFrame"] {{
        border: 1px solid #E0E0E0 !important;
        border-radius: 8px !important;
        overflow: hidden !important;
    }}
    </style>
    """, unsafe_allow_html=True)
    
    # Render dropdown with empty label for compact design
    # Use a unique key for Streamlit's internal state management
    selectbox_key = f"{key}_selectbox"
    selected_option = st.selectbox(
        "",
        options=options,
        index=current_index,
        key=selectbox_key
    )
    
    # Store the index in session state for consistency with button selector
    # Streamlit stores the string value in selectbox_key, but we store index in the original key
    if selected_option in options:
        st.session_state[key] = options.index(selected_option)
    
    return selected_option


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
    
    # Create container for filters - single row, compact alignment
    # CSS is handled globally in layout.py and in render_page_overview
    
    # Single row: state dropdown, start date, end date, spacer - equal sizing
    col_state, col_start, col_end, col_spacer = st.columns([1.2, 1.2, 1.2, 4], vertical_alignment="center")
    
    selected_states = []
    date_range = None
    
    # STATE FILTER
    with col_state:
        if 'state' in df.columns and df['state'].notna().any():
            available_states = sorted(df['state'].dropna().unique().tolist())
            if len(available_states) > 0:
                state_options = ["All States"] + available_states
                current_index = 0
                if st.session_state.overview_state_filter and len(st.session_state.overview_state_filter) > 0:
                    selected_state_name = st.session_state.overview_state_filter[0]
                    if selected_state_name in state_options:
                        current_index = state_options.index(selected_state_name)
                
                selected_state = st.selectbox(
                    "", options=state_options, index=current_index,
                    key="overview_state_selectbox", label_visibility="hidden"
                )
                selected_states = [] if selected_state == "All States" else [selected_state]
                st.session_state.overview_state_filter = selected_states
    
    # DATE RANGE FILTER - Two date pickers
    min_date, max_date, has_transaction_data = get_date_range_for_filter(df, transaction_df)
    if min_date and max_date:
        # Get saved range or use defaults
        saved_range = st.session_state.overview_time_filter
        if saved_range and len(saved_range) == 2:
            default_start = saved_range[0] if isinstance(saved_range[0], date) else min_date
            default_end = saved_range[1] if isinstance(saved_range[1], date) else max_date
        else:
            default_start, default_end = min_date, max_date
        
        with col_start:
            start_date = st.date_input(
                "", value=default_start, min_value=min_date, max_value=max_date,
                key="overview_start_date", label_visibility="hidden"
            )
        
        with col_end:
            end_date = st.date_input(
                "", value=default_end, min_value=min_date, max_value=max_date,
                key="overview_end_date", label_visibility="hidden"
            )
        
        # Ensure start <= end
        if start_date > end_date:
            start_date, end_date = end_date, start_date
        
        date_range = (start_date, end_date)
        st.session_state.overview_time_filter = date_range
    
    # Return filter values
    return selected_states, date_range


def apply_overview_filters(
    df: pd.DataFrame, 
    transaction_df: Optional[pd.DataFrame], 
    selected_states: List[str], 
    date_range: Optional[Tuple]
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Apply state and time filters to user and transaction data.
    
    Args:
        df: User DataFrame
        transaction_df: Transaction DataFrame
        selected_states: List of state names to filter by (empty = all states)
        date_range: Tuple of (start_date, end_date) or None (no date filter)
        
    Returns:
        Tuple of (df_filtered, transaction_df_filtered)
    """
    # Start with original data
    df_filtered = df.copy()
    transaction_df_filtered = transaction_df.copy() if transaction_df is not None else None
    
    # Apply state filter to user data
    if selected_states and len(selected_states) > 0:
        if 'state' in df_filtered.columns:
            initial_count = len(df_filtered)
            df_filtered = df_filtered[df_filtered['state'].isin(selected_states)].copy()
            print(f"[DEBUG] Applied state filter: {len(df_filtered):,} users after filtering (from {initial_count:,})")
        else:
            print("[WARNING] 'state' column not found in user data, cannot apply state filter")
    
    # Apply date filter to transaction data
    if date_range and transaction_df_filtered is not None:
        if 'fechaf' not in transaction_df_filtered.columns:
            print("[WARNING] 'fechaf' column not found in transaction data, cannot apply date filter")
        else:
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
    
    # If state filter was applied, also filter transaction data by user IDs
    if selected_states and len(selected_states) > 0 and transaction_df_filtered is not None:
        if 'id_user' in df_filtered.columns and 'id_user' in transaction_df_filtered.columns:
            user_ids_filtered = df_filtered['id_user'].unique()
            initial_count = len(transaction_df_filtered)
            transaction_df_filtered = transaction_df_filtered[
                transaction_df_filtered['id_user'].isin(user_ids_filtered)
            ].copy()
            print(f"[DEBUG] Applied user ID filter: {len(transaction_df_filtered):,} transactions (from {initial_count:,}) for {len(user_ids_filtered):,} users")
        else:
            if 'id_user' not in df_filtered.columns:
                print("[WARNING] 'id_user' column not found in user data, cannot filter transactions by user")
            if transaction_df_filtered is not None and 'id_user' not in transaction_df_filtered.columns:
                print("[WARNING] 'id_user' column not found in transaction data, cannot filter by user")
    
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
    - Monthly average amount (from pre-processed data OR calculated)
    - Current churn status pie chart (from pre-processed data OR calculated)
    """
    # Page header with title only (no subtitle)
    page_header("Overview & KPIs")
    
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
            st.info("💡 You can try running 'python dashboard6.py --preprocess' manually to generate the data.")
            return  # Don't continue rendering if preprocessing failed
    
    # ========== FILTERS ==========
    # CSS is handled globally in layout.py - no additional spacing needed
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
        with st.spinner("🔄 Loading full transaction data for filtering..."):
            transaction_df_full, trans_error = load_transaction_data_for_filters(
                "ReferenceFiles/combined_transactions (1).csv"
            )
            if transaction_df_full is not None:
                transaction_df = transaction_df_full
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
    
    # Validate filtered data
    if len(df_filtered) == 0:
        st.warning("⚠️ No users match the selected filters. Please adjust your filter selections.")
        return
    
    if transaction_df_filtered is not None and len(transaction_df_filtered) == 0:
        st.warning("⚠️ No transactions found in the selected date range. Charts may not display correctly.")
    
    # Determine if we have filtered transaction data available (for KPI calculation)
    has_filtered_transactions = (transaction_df_filtered is not None and 
                                 len(transaction_df_filtered) > 0)
    
    # ========== KPI CARDS ==========
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df_filtered.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df_filtered.columns else 'churn_probability'
    
    # Calculate churn status for KPI card (actual churn status percentage)
    churn_status_for_kpi = None
    try:
        # Try to calculate churn status using the same logic as before
        if filter_type == "state":
            # State filter: ALWAYS recalculate from filtered data
            if has_filtered_transactions:
                try:
                    churn_status_for_kpi = calculate_current_churn_status(df_filtered, transaction_df_filtered)
                except Exception as e:
                    print(f"[WARNING] Could not calculate churn status for KPI: {str(e)}")
                    churn_status_for_kpi = load_preprocessed_churn_status()
            else:
                churn_status_for_kpi = load_preprocessed_churn_status()
        elif filter_type == "date_only":
            # Date filter: recalculate from filtered transaction data if available
            if has_filtered_transactions:
                try:
                    churn_status_for_kpi = calculate_current_churn_status(df_filtered, transaction_df_filtered)
                except Exception as e:
                    print(f"[WARNING] Could not calculate churn status for KPI: {str(e)}")
                    churn_status_for_kpi = load_preprocessed_churn_status()
            else:
                churn_status_for_kpi = load_preprocessed_churn_status()
        else:
            # No filters: use pre-processed data
            churn_status_for_kpi = load_preprocessed_churn_status()
            if churn_status_for_kpi is None or len(churn_status_for_kpi) == 0:
                # Fallback: calculate if no pre-processed data
                if has_filtered_transactions:
                    try:
                        churn_status_for_kpi = calculate_current_churn_status(df_filtered, transaction_df_filtered)
                    except Exception as e:
                        print(f"[WARNING] Could not calculate churn status for KPI: {str(e)}")
    except Exception as e:
        print(f"[WARNING] Error calculating churn status for KPI: {str(e)}")
        churn_status_for_kpi = None
    
    # Calculate actual churn status percentage
    churn_status_percentage = 0.0
    if churn_status_for_kpi is not None and len(churn_status_for_kpi) > 0:
        if 'churn' in churn_status_for_kpi.columns:
            churned_count = churn_status_for_kpi['churn'].sum()
            total_count = len(churn_status_for_kpi)
            churn_status_percentage = (churned_count / total_count * 100) if total_count > 0 else 0.0
    
    try:
        stats = get_user_statistics(df_filtered, prediction_col=pred_col, probability_col=prob_col)
        # Add churn status percentage to stats
        stats['churn_status_percentage'] = round(churn_status_percentage, 2)
        kpi_summary_cards(stats)
    except Exception as e:
        error_message(f"Could not generate KPI cards: {str(e)}")
    
    # ========== SIDE-BY-SIDE LAYOUT: MONTHLY TRENDS & GEOGRAPHIC DISTRIBUTION ==========
    col_trends, col_risk = st.columns(2)  # Equal 50/50 split
    
    # LEFT COLUMN: Monthly Trends
    with col_trends:
            section_header("Monthly Trends")
            
            # Chart selector using dropdown selector
            chart_selection = render_dropdown_selector(
                options=["Churn Rate", "Transactions", "Average Amount"],
                key="trend_chart_selection",
                default_index=0
            )
            
            # Load all data (for fast switching between charts)
            # IMPROVED LOGIC: Always use filtered data when filters are active
            # Priority: filtered transaction data > filtered pre-processed > pre-processed
            
            # Note: has_filtered_transactions is already defined before KPI section
            
            # ========== LOAD MONTHLY CHURN ==========
            if filter_type == "state":
                # State filter ALWAYS requires recalculation from filtered transaction data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating monthly churn from filtered transaction data (this may take a moment)..."):
                        try:
                            monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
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
                    with st.spinner("🔄 Calculating monthly churn from filtered transaction data..."):
                        try:
                            monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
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
                        with st.spinner("🔄 Calculating monthly churn from transaction data..."):
                            try:
                                monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
                            except Exception as e:
                                monthly_churn = None
                                st.error(f"❌ Could not calculate monthly churn: {str(e)}")
            
            # ========== LOAD MONTHLY METRICS (for Transactions and Average Amount charts) ==========
            if filter_type == "state":
                # State filter ALWAYS requires recalculation from filtered transaction data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating monthly metrics from filtered transaction data..."):
                        try:
                            monthly_metrics = aggregate_monthly_metrics(transaction_df_filtered)
                            # Add avg_amount_per_user if not present
                            if monthly_metrics is not None and len(monthly_metrics) > 0:
                                if 'avg_amount_per_user' not in monthly_metrics.columns:
                                    if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                                        monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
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
                    with st.spinner("🔄 Calculating monthly metrics from filtered transaction data..."):
                        try:
                            monthly_metrics = aggregate_monthly_metrics(transaction_df_filtered)
                            # Add avg_amount_per_user if not present
                            if monthly_metrics is not None and len(monthly_metrics) > 0:
                                if 'avg_amount_per_user' not in monthly_metrics.columns:
                                    if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                                        monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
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
                        with st.spinner("🔄 Calculating monthly metrics from transaction data..."):
                            try:
                                monthly_metrics = aggregate_monthly_metrics(transaction_df_filtered)
                                # Add avg_amount_per_user if not present
                                if monthly_metrics is not None and len(monthly_metrics) > 0:
                                    if 'avg_amount_per_user' not in monthly_metrics.columns:
                                            if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                                                monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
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
                            chart_container("", chart_opts, height=400)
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
            
            elif chart_selection == "Average Amount":
                # Render Average Amount chart
                if monthly_metrics is not None and len(monthly_metrics) > 0:
                    try:
                        # Use pre-processed plotting functions if data is pre-processed format
                        if 'avg_amount_per_user' in monthly_metrics.columns or ('total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns):
                            amount_chart = plot_monthly_avg_amount_per_user_from_preprocessed(monthly_metrics)
                        else:
                            # Use real-time plotting functions
                            amount_chart = plot_monthly_avg_amount_per_user_from_preprocessed(monthly_metrics)
                        chart_container("Monthly Average Amount", amount_chart, height=400)
                    except Exception as e:
                        warning_message(f"Could not generate average amount trend: {str(e)}")
                elif transaction_df_filtered is not None and len(transaction_df_filtered) > 0:
                    # If no pre-processed data, try direct plotting from filtered transaction_df
                    try:
                        amount_chart = plot_monthly_avg_amount_per_user(transaction_df_filtered, df_filtered)
                        chart_container("Monthly Average Amount", amount_chart, height=400)
                    except Exception as e:
                        warning_message(f"Could not generate average amount trend: {str(e)}")
                else:
                    info_message(
                        "Average amount trends not available. "
                        "Please adjust filters or ensure transaction data is loaded."
                    )
    
    # RIGHT COLUMN: Geographic Distribution
    with col_risk:
            section_header("Geographic Distribution")
            
            # Metric selector for map using dropdown selector
            map_metric = render_dropdown_selector(
                options=["User Count", "Churn Rate", "Risk Percentage"],
                key="map_metric_selector",
                default_index=0
            )
            
            # Generate and display map (Choropleth)
            try:
                mexican_map = plot_mexican_state_map(
                    df_filtered,
                    metric=map_metric,
                    state_col='state'
                )
                st.plotly_chart(mexican_map, use_container_width=True)
            except Exception as e:
                error_message(f"Could not generate map: {str(e)}")
    
    # ========== DATA SOURCE SECTION AT BOTTOM ==========
    # Get current data path from session state or use default
    current_data_path = st.session_state.get('current_data_path', "ReferenceFiles/pase_integrada (3).csv")
    render_page_footer_data_source(
        current_data_path,
        "ReferenceFiles/combined_transactions (1).csv",
        df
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
    page_header("Risk Analysis")
    
    # Apply global selectbox styling for this page - white background, black text, smaller size
    st.markdown("""
    <style>
    .stSelectbox {
        max-width: 180px !important;
    }
    .stSelectbox [data-baseweb="select"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CCCCCC !important;
        border-radius: 4px !important;
        min-height: 36px !important;
        max-height: 40px !important;
    }
    .stSelectbox [data-baseweb="select"] > div,
    .stSelectbox [data-baseweb="select"] > div > div {
        background-color: transparent !important;
        background: transparent !important;
    }
    .stSelectbox [data-baseweb="select"] * {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        font-size: 0.85rem !important;
    }
    .stSelectbox [data-baseweb="select"] svg {
        fill: #000000 !important;
    }
    /* Dropdown menu styling */
    div[role="listbox"], ul[role="listbox"], 
    div[data-baseweb="popover"], div[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
    }
    div[role="listbox"] *, ul[role="listbox"] *,
    div[data-baseweb="popover"] *, div[data-baseweb="menu"] * {
        color: #000000 !important;
        background-color: #FFFFFF !important;
    }
    [role="option"]:hover {
        background-color: #E0E0E0 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Determine which columns to use (flexible detection)
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # ========== SIDE BY SIDE LAYOUT ==========
    col_ml, col_user = st.columns(2)
    
    # LEFT COLUMN: CHURN TREND WITH ML PREDICTION
    with col_ml:
        section_header("Churn Trend with ML Prediction")
        
        # Add spacer to align with right column's filter section
        st.markdown("<div style='height: 76px;'></div>", unsafe_allow_html=True)
        
        # Load pre-processed monthly churn
        monthly_churn = load_preprocessed_monthly_churn()
        if monthly_churn is not None and len(monthly_churn) > 0:
            try:
                churn_trend_chart = plot_monthly_churn_with_ml_prediction(monthly_churn, df)
                chart_container("", churn_trend_chart, height=500)
            except Exception as e:
                error_message(f"Could not generate churn trend chart: {str(e)}")
        else:
            info_message(
                "Churn trend data not available. "
                "Please run 'python dashboard6.py --preprocess' to generate pre-processed data."
            )
    
    # RIGHT COLUMN: USER ANALYSIS - CHURNED USERS ONLY
    with col_user:
        section_header("User Analysis (Predicted Churned)")
        
        # Filter to only predicted churned users
        if pred_col in df.columns:
            # Handle multiple prediction formats
            if df[pred_col].dtype == bool:
                churned_mask = df[pred_col] == True
            elif df[pred_col].dtype in ['int64', 'int32', 'int16', 'int8', int]:
                churned_mask = df[pred_col] == 1
            else:
                churned_mask = (df[pred_col] == 1) | (df[pred_col] == 1.0) | (df[pred_col] == True)
            
            churned_df = df[churned_mask].copy()
            churned_count = len(churned_df)
        else:
            churned_df = df.copy()
            churned_count = len(df)
        
        # Two dropdowns side by side - closer together
        col_dd1, col_dd2, _ = st.columns([1, 1, 4])
        
        with col_dd1:
            distribution_view = st.selectbox(
                "Distribution",
                ["Risk Level", "Tier"],
                key="user_analysis_distribution",
                label_visibility="collapsed"
            )
        
        with col_dd2:
            analyze_by = st.selectbox(
                "Analyze By",
                ["None", "Age", "Gender", "Transaction Amount", "Top 5 Occupations"],
                key="user_analysis_analyze_by",
                label_visibility="collapsed"
            )
        
        # Show churned user count
        st.caption(f"Analyzing {churned_count:,} predicted churned users")
        
        # Determine group_by based on distribution_view dropdown
        group_by = "tier" if distribution_view == "Tier" else "risk"
        
        # Generate chart based on dropdown selections
        try:
            if analyze_by != "None":
                # Analyze By dropdown takes priority - uses group_by from Distribution dropdown
                if analyze_by == "Age":
                    chart = plot_age_by_risk_distribution(churned_df.copy(), group_by=group_by, debug=True)
                elif analyze_by == "Gender":
                    chart = plot_gender_by_risk_distribution(churned_df.copy(), group_by=group_by, debug=True)
                elif analyze_by == "Transaction Amount":
                    chart = plot_transaction_amount_by_risk_distribution(churned_df.copy(), group_by=group_by, debug=True)
                elif analyze_by == "Top 5 Occupations":
                    chart = plot_top_occupations_by_risk_distribution(churned_df.copy(), group_by=group_by, debug=True)
                else:
                    chart = plot_risk_level_distribution(churned_df.copy(), debug=True)
                chart_container("", chart, height=550)
            else:
                # Use Distribution dropdown for simple distribution view
                if distribution_view == "Risk Level":
                    if prob_col in churned_df.columns:
                        risk_chart = plot_risk_level_distribution(churned_df.copy(), debug=True)
                        chart_container("", risk_chart, height=550)
                    else:
                        error_message(f"Probability column not found.")
                        empty_chart = {
                            "title": {"text": "Risk Level Distribution - No Data", "left": "center"},
                            "xAxis": {"type": "category", "data": []},
                            "yAxis": {"type": "value", "name": "Count"},
                            "series": [{"type": "bar", "data": []}]
                        }
                        chart_container("", empty_chart, height=550)
                else:  # Tier view
                    if 'share_tier' in churned_df.columns:
                        tier_chart = plot_tier_distribution(churned_df.copy(), debug=True)
                        chart_container("", tier_chart, height=550)
                    else:
                        error_message("Tier column 'share_tier' not found.")
                        empty_chart = {
                            "title": {"text": "Tier Distribution - No Data", "left": "center"},
                            "xAxis": {"type": "category", "data": []},
                            "yAxis": {"type": "value", "name": "Count"},
                            "series": [{"type": "bar", "data": []}]
                        }
                        chart_container("", empty_chart, height=550)
        except Exception as e:
            error_message(f"Could not generate chart: {str(e)}")
            empty_chart = {
                "title": {"text": "Distribution - Error", "left": "center"},
                "xAxis": {"type": "category", "data": []},
                "yAxis": {"type": "value", "name": "Count"},
                "series": [{"type": "bar", "data": []}]
            }
            chart_container("", empty_chart, height=550)
    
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
            
            styled_dataframe(display_df, title=None)
            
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
    - Strategy cards on the left with percentages and descriptions
    - Churn tendency line chart on the right showing historical data and strategy projections
    - Interactive strategy selection
    """
    page_header("Predictions & Scenarios")
    
    # Apply global selectbox styling for this page - white background, black text, smaller size
    st.markdown("""
    <style>
    .stSelectbox {
        max-width: 180px !important;
    }
    .stSelectbox [data-baseweb="select"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CCCCCC !important;
        border-radius: 4px !important;
        min-height: 36px !important;
        max-height: 40px !important;
    }
    .stSelectbox [data-baseweb="select"] > div,
    .stSelectbox [data-baseweb="select"] > div > div {
        background-color: transparent !important;
    }
    .stSelectbox [data-baseweb="select"] * {
        color: #000000 !important;
        font-size: 0.85rem !important;
    }
    .stSelectbox [data-baseweb="select"] svg {
        fill: #000000 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state for strategy selection
    if 'selected_strategies' not in st.session_state:
        st.session_state.selected_strategies = []
    
    # Get prediction columns
    pred_col = 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    # Calculate at-risk percentage based on tier filter (if tier filter is active)
    risk_percentage = 0
    tier_filter_active = False
    try:
        # Check if tier filter is active in sidebar filters
        segment_filter = st.session_state.get('filters', {}).get('segment')
        tier_filter_value = None
        
        # Get tier filter from sidebar (segment filter)
        if segment_filter and isinstance(segment_filter, list) and len(segment_filter) > 0:
            # If segment filter has one tier (not 'All'), use it
            if 'All' not in segment_filter and len(segment_filter) == 1:
                tier_filter_value = segment_filter[0]  # e.g., 'Tier 1', 'Tier 2', 'Tier 3'
                # Convert to format used in share_tier column (might be 'Tier 1' or '1')
                tier_filter_value = tier_filter_value.replace('Tier ', '').strip()
        
        # Fallback: check page 2 tier filter if available
        if not tier_filter_value:
            tier_filter_value = st.session_state.get('churn_analysis_tier_filter', 'All')
            if tier_filter_value != 'All':
                tier_filter_value = tier_filter_value.replace('Tier ', '').strip() if isinstance(tier_filter_value, str) else str(tier_filter_value)
            else:
                tier_filter_value = None
        
        # Calculate risk percentage with tier filter
        if tier_filter_value and 'share_tier' in df.columns:
            tier_filter_active = True
            # Filter users by tier - try both formats (e.g., '1' and 'Tier 1')
            tier_filtered_df = df[
                (df['share_tier'] == tier_filter_value) | 
                (df['share_tier'] == f'Tier {tier_filter_value}') |
                (df['share_tier'].astype(str).str.replace('Tier ', '', regex=False) == str(tier_filter_value))
            ].copy()
            
            if len(tier_filtered_df) > 0 and prob_col in tier_filtered_df.columns:
                # Calculate at-risk users (probability > 0.5 or prediction == 1)
                at_risk_mask = (tier_filtered_df[prob_col] > 0.5) | (tier_filtered_df[pred_col] == 1)
                at_risk_count = at_risk_mask.sum()
                risk_percentage = round((at_risk_count / len(tier_filtered_df)) * 100, 0)
            else:
                # Fallback: calculate from all users if tier filter doesn't have data
                if prob_col in df.columns:
                    at_risk_mask = (df[prob_col] > 0.5) | (df[pred_col] == 1)
                    at_risk_count = at_risk_mask.sum()
                    risk_percentage = round((at_risk_count / len(df)) * 100, 0)
        else:
            # No tier filter: calculate from all users
            if prob_col in df.columns:
                at_risk_mask = (df[prob_col] > 0.5) | (df[pred_col] == 1)
                at_risk_count = at_risk_mask.sum()
                risk_percentage = round((at_risk_count / len(df)) * 100, 0)
    except Exception as e:
        warning_message(f"Could not calculate risk percentage: {str(e)}")
        risk_percentage = 0
    
    # Strategy definitions
    STRATEGY_CALLS_PCT = 2  # +2% improvement
    STRATEGY_TRANSACTION_PCT = 5  # +5% improvement
    
    # Strategy selection from checkboxes (4 categories)
    strategy_tier = st.session_state.get('strategy_tier', False)
    strategy_trans_amt = st.session_state.get('strategy_trans_amt', False)
    strategy_antiguedad = st.session_state.get('strategy_antiguedad', False)
    strategy_gender = st.session_state.get('strategy_gender', False)
    
    # Strategy percentages for each category
    STRATEGY_TIER_PCT = 3
    STRATEGY_TRANS_AMT_PCT = 2
    STRATEGY_ANTIGUEDAD_PCT = 2
    STRATEGY_GENDER_PCT = 4
    
    # Calculate combined effect
    combined_pct = 0
    if strategy_tier:
        combined_pct += STRATEGY_TIER_PCT
    if strategy_trans_amt:
        combined_pct += STRATEGY_TRANS_AMT_PCT
    if strategy_antiguedad:
        combined_pct += STRATEGY_ANTIGUEDAD_PCT
    if strategy_gender:
        combined_pct += STRATEGY_GENDER_PCT
    
    # Forecast horizon selector
    forecast_horizon = st.selectbox(
        "Forecast Horizon (Months)",
        [3, 6, 12],
        index=1,
        key='strategy_forecast_horizon',
        label_visibility="collapsed"
    )
    
    vertical_space()
    
    # Two-column layout: Cards on left, Chart on right
    col_left, col_right = st.columns([1, 2])  # 33% left, 67% right
    
    with col_left:
        st.markdown("<p style='color: #003366; font-weight: 600; font-size: 1.75rem; border-bottom: 2px solid #E0E0E0; margin-bottom: 0.5rem; padding-bottom: 0.5rem;'>Strategy Cards</p>", unsafe_allow_html=True)
        
        # At Risk Card (always shown, no checkbox)
        strategy_card(
            percentage=f"{int(risk_percentage)}%",
            title="At Risk",
            badge_text="Tier Filter" if tier_filter_active else None,
            color=COLORS['danger'],
            bar_percentage=min(risk_percentage, 100),
            clickable=False,
            compact=True
        )
        
        # Helper function to create a card with checkbox inside
        def strategy_card_with_checkbox(pct: str, title: str, color: str, session_key: str, checkbox_key: str):
            """Create a card with checkbox visually inside."""
            # Card with minimal margin, full width
            st.markdown(f'''
            <div style="background-color: white; padding: 0.5rem 0.8rem 0.5rem 2.2rem; border-radius: 6px; border: 1px solid #E0E0E0; margin-bottom: -1.2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08); height: 65px; display: flex; flex-direction: column; justify-content: center; width: 100%;">
                <div style="font-size: 1.5rem; font-weight: 700; color: {color}; line-height: 1.2;">{pct}</div>
                <div style="font-size: 0.8rem; color: #333333; font-weight: 500;">{title}</div>
            </div>
            ''', unsafe_allow_html=True)
            checked = st.checkbox(" ", value=st.session_state.get(session_key, False), key=checkbox_key, label_visibility="collapsed")
            if checked != st.session_state.get(session_key, False):
                st.session_state[session_key] = checked
                st.rerun()
            return checked
        
        # CSS to position checkboxes inside cards and minimize spacing
        st.markdown("""
        <style>
        /* Pull checkbox up into the card and eliminate its space */
        [data-testid="stCheckbox"] {
            position: relative;
            top: -55px;
            left: 6px;
            margin-bottom: -28px !important;
        }
        /* Remove extra padding from column */
        [data-testid="column"] > div {
            padding: 0 !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # 4 Strategy Cards with checkbox inside
        tier_checked = strategy_card_with_checkbox("+3%", "Tier", "#3498DB", "strategy_tier", "strategy_tier_cb")
        trans_amt_checked = strategy_card_with_checkbox("+2%", "Transaction Amount", "#2C3E50", "strategy_trans_amt", "strategy_trans_amt_cb")
        antiguedad_checked = strategy_card_with_checkbox("+2%", "Antiguedad", "#1ABC9C", "strategy_antiguedad", "strategy_antiguedad_cb")
        gender_checked = strategy_card_with_checkbox("+4%", "Gender", "#9B59B6", "strategy_gender", "strategy_gender_cb")
    
    with col_right:
        # Load pre-processed monthly churn for predictions
        monthly_churn = load_preprocessed_monthly_churn()
        if monthly_churn is not None and len(monthly_churn) > 0:
            try:
                # Build strategies list from selected strategies
                # Note: reduction_pct should be positive - it represents churn reduction (improvement)
                strategies_list = []
                
                if strategy_tier:
                    strategies_list.append({"name": "Tier", "reduction_pct": STRATEGY_TIER_PCT})
                if strategy_trans_amt:
                    strategies_list.append({"name": "Transaction Amount", "reduction_pct": STRATEGY_TRANS_AMT_PCT})
                if strategy_antiguedad:
                    strategies_list.append({"name": "Antiguedad", "reduction_pct": STRATEGY_ANTIGUEDAD_PCT})
                if strategy_gender:
                    strategies_list.append({"name": "Gender", "reduction_pct": STRATEGY_GENDER_PCT})
                
                # No need to add "All Combined" - strategies are automatically combined in the chart
                
                # Generate strategy chart - use preprocessed monthly churn data
                strategy_chart = plot_total_users_tendency_with_strategies(
                    monthly_churn=monthly_churn,
                    strategies=strategies_list if strategies_list else None,
                    future_months=forecast_horizon
                )
                
                # Update chart title and subtitle
                if 'title' in strategy_chart:
                    strategy_chart['title'] = {
                        "text": "CHURN",
                        "left": "center",
                        "textStyle": {"fontSize": 18, "fontWeight": "bold"}
                    }
                
                st.markdown("<p style='color: #003366; font-weight: 600; font-size: 1.75rem; border-bottom: 2px solid #E0E0E0; margin-bottom: 1rem; padding-bottom: 0.5rem;'>Churn</p>", unsafe_allow_html=True)
                st.markdown("<p style='color: #666666; font-size: 0.9rem; margin-top: -0.5rem; margin-bottom: 0.5rem;'>Line tendency describing the application for each strategy</p>", unsafe_allow_html=True)
                chart_container(
                    "",
                    strategy_chart,
                    height=500
                )
            except Exception as e:
                warning_message(f"Could not generate strategy chart: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
        else:
            info_message(
                "Strategy scenarios require pre-processed data. "
                "Run 'python dashboard6.py --preprocess' to generate it."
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
        page_title="Churn Risk Dashboard 6",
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
    
    # Check for pre-processed data
    if not PROCESSED_DATA_DIR.exists():
        st.sidebar.warning("⚠️ Pre-processed data not found!")
        st.sidebar.info("Run 'python dashboard6.py --preprocess' to pre-process data, or the dashboard will auto-run it.")
        st.sidebar.info("Dashboard will calculate data in real-time (slower but works).")
    
    # ========== DATA LOADING SECTION ==========
    # Handle file upload from page 1 (if any)
    uploaded_file = None
    if 'page1_uploaded_file' in st.session_state and st.session_state.page1_uploaded_file:
        uploaded_file = st.session_state.page1_uploaded_file
        # Save uploaded file temporarily
        temp_path = Path("temp_uploaded_data.csv")
        try:
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            data_path = str(temp_path)
            st.session_state.page1_file_processed = True
            st.session_state.current_data_path = data_path
        except Exception as e:
            st.error(f"Error saving uploaded file: {str(e)}")
            data_path = "ReferenceFiles/pase_integrada (3).csv"
            st.session_state.current_data_path = data_path
    else:
        data_path = "ReferenceFiles/pase_integrada (3).csv"
        st.session_state.current_data_path = data_path
    
    # Load transaction data (for fallback calculation if pre-processed data not available)
    # Note: We load a sample for quick checks, but full preprocessing will load complete dataset
    transaction_df = None
    trans_error = None
    transaction_file_path = "ReferenceFiles/combined_transactions (1).csv"
    
    try:
        transaction_df, trans_error = load_transaction_data_safe(transaction_file_path)
        # Lowkey mention - no detailed messages
    except Exception as e:
        # Continue anyway - dashboard will try to use pre-processed data or show messages
        pass
    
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
        # This will be called by Streamlit when running: streamlit run dashboard6.py
        main()

