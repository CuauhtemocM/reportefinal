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
    file_uploader_section, styled_dataframe, top_n_table,
    success_message, error_message, info_message, warning_message,
    loading_spinner, vertical_space, divider, get_color_scheme, strategy_card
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
    
    Args:
        user_df: User DataFrame with state column
        metric: Metric to display ("User Count", "Churn Rate", "Risk Percentage")
        state_col: Column name for state (default: 'state')
        
    Returns:
        Plotly figure object for the map
    """
    if state_col not in user_df.columns:
        raise ValueError(f"State column '{state_col}' not found in DataFrame")
    
    # Get state mapping
    state_mapping = get_mexican_state_mapping()
    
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
    
    # Convert state codes to full names
    state_data['state_name'] = state_data[state_col].map(state_mapping)
    # Handle unknown codes - keep original code if not found
    state_data['state_name'] = state_data['state_name'].fillna(state_data[state_col])
    
    # Create state centroids for Mexico (approximate coordinates)
    # Using approximate centroids since we don't have GeoJSON
    mexico_state_centroids = {
        'Estado de México': {'lat': 19.4969, 'lon': -99.7233},
        'Nuevo León': {'lat': 25.5922, 'lon': -100.0000},
        'Veracruz': {'lat': 19.1738, 'lon': -96.1342},
        'Jalisco': {'lat': 20.6597, 'lon': -103.3496},
        'Baja California': {'lat': 30.8406, 'lon': -115.2838},
        'Ciudad de México': {'lat': 19.4326, 'lon': -99.1332},
        'Puebla': {'lat': 19.0414, 'lon': -98.2063},
        'Tamaulipas': {'lat': 23.7363, 'lon': -99.1419},
        'Sonora': {'lat': 29.0953, 'lon': -110.9540},
        'Chihuahua': {'lat': 28.6353, 'lon': -106.0889},
        'Coahuila': {'lat': 27.0586, 'lon': -101.7066},
        'Chiapas': {'lat': 16.7569, 'lon': -93.1292},
        'Guanajuato': {'lat': 21.0160, 'lon': -101.2574},
        'Sinaloa': {'lat': 25.1721, 'lon': -107.4655},
        'Guerrero': {'lat': 17.4392, 'lon': -99.5451},
        'Michoacán': {'lat': 19.5665, 'lon': -101.7068},
        'Yucatán': {'lat': 20.6843, 'lon': -89.0943},
        'San Luis Potosí': {'lat': 22.1565, 'lon': -100.9855},
        'Quintana Roo': {'lat': 19.1817, 'lon': -88.4016},
        'Hidalgo': {'lat': 20.0911, 'lon': -98.7624},
        'Tabasco': {'lat': 18.0000, 'lon': -92.9000},
        'Durango': {'lat': 24.0277, 'lon': -104.6538},
        'Querétaro': {'lat': 20.5888, 'lon': -100.3899},
        'Morelos': {'lat': 18.6813, 'lon': -99.1013},
        'Oaxaca': {'lat': 17.0732, 'lon': -96.7266},
        'Aguascalientes': {'lat': 21.8853, 'lon': -102.2916},
        'Tlaxcala': {'lat': 19.3182, 'lon': -98.2378},
        'Colima': {'lat': 19.2452, 'lon': -103.7241},
        'Zacatecas': {'lat': 22.7709, 'lon': -102.5832},
        'Baja California Sur': {'lat': 24.1426, 'lon': -110.3128},
        'Campeche': {'lat': 19.8301, 'lon': -90.5349}
    }
    
    # Add coordinates to state data
    state_data['lat'] = state_data['state_name'].map(lambda x: mexico_state_centroids.get(x, {}).get('lat', 23.6345))
    state_data['lon'] = state_data['state_name'].map(lambda x: mexico_state_centroids.get(x, {}).get('lon', -102.5528))
    
    # Create scatter map with bubble sizes proportional to value
    fig = go.Figure()
    
    # Add scatter points for each state
    fig.add_trace(go.Scattergeo(
        lon=state_data['lon'],
        lat=state_data['lat'],
        text=state_data['state_name'] + '<br>' + value_name + ': ' + state_data['value'].astype(str),
        mode='markers+text',
        marker=dict(
            size=state_data['value'] / state_data['value'].max() * 50 + 10,  # Scale marker size
            color=state_data['value'],
            colorscale=color_scale,
            showscale=True,
            colorbar=dict(title=value_name),
            line=dict(width=1, color='white')
        ),
        name=value_name,
        hovertemplate='<b>%{text}</b><extra></extra>'
    ))
    
    # Update layout for Mexico
    fig.update_geos(
        center=dict(lat=23.6345, lon=-102.5528),  # Center of Mexico
        projection_scale=4.5,
        visible=True,
        resolution=50,
        showcountries=True,
        countrycolor="gray",
        showocean=True,
        oceancolor="lightblue",
        showlakes=True,
        lakecolor="lightblue",
        showrivers=True,
        rivercolor="lightblue"
    )
    
    fig.update_layout(
        title=dict(
            text=f"Mexican States - {value_name}",
            x=0.5,
            font=dict(size=18)
        ),
        geo=dict(
            scope='world',
            lonaxis_range=[-120, -85],
            lataxis_range=[14, 33]
        ),
        height=600,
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
            "title": {"text": "Monthly Churn Rate with ML Prediction", "left": "center"},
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
    all_churn_rates = churn_rates + [float(round(predicted_churn_rate, 2))]
    
    # Create annotations for KPI indicators (historical only)
    mark_points = []
    for i, change in enumerate(changes[1:], 1):
        if pd.notna(change):
            mark_points.append({
                "name": f"{'↑' if change > 0 else '↓'} {abs(float(change)):.2f}%",
                "coord": [i, float(churn_rates[i])],
                "itemStyle": {"color": "#DC3545" if change > 0 else "#28A745"}
            })
    
    # Add marker for predicted month
    predicted_index = len(months)  # Index of predicted month
    mark_points.append({
        "name": "Predicted",
        "coord": [predicted_index, float(round(predicted_churn_rate, 2))],
        "itemStyle": {"color": "#FF9800"},
        "symbol": "diamond",
        "symbolSize": 15
    })
    
    return {
        "title": {
            "text": "Monthly Churn Rate with ML Prediction",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: {c}%"
        },
        "xAxis": {
            "type": "category",
            "data": all_months,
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
            "data": all_churn_rates,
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


def plot_total_users_tendency_with_strategies(
    monthly_churn: pd.DataFrame,
    strategies: Optional[List[Dict]] = None,
    future_months: int = 6,
    debug: bool = False
) -> Dict:
    """
    Plot total users tendency with strategy predictions based on churn trend.
    
    Similar structure to plot_monthly_churn_with_ml_prediction() but shows total users
    instead of churn rate, and predicts based on month-by-month churn percentage change trend.
    
    Args:
        monthly_churn: Pre-processed monthly churn DataFrame with 'month', 'total_users', 'churn_rate_pct' columns
        strategies: List of strategy dicts with 'name' and 'reduction_pct' (default: None)
        future_months: Number of future months to predict (default: 6)
        debug: If True, print debug information
        
    Returns:
        ECharts options dict for line chart with historical total users + strategy predictions
    """
    if monthly_churn is None or len(monthly_churn) == 0:
        return {
            "title": {"text": "Total Users Tendency", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Total Users"},
            "series": []
        }
    
    # Ensure month is datetime
    if monthly_churn['month'].dtype != 'datetime64[ns]':
        monthly_churn['month'] = pd.to_datetime(monthly_churn['month'])
    
    # Prepare historical data
    months = [str(m.strftime('%Y-%m')) for m in monthly_churn['month']]
    total_users = [int(users) for users in monthly_churn['total_users'].tolist()]
    
    # Calculate percentage change in churn rate (trend)
    if 'change_pct' not in monthly_churn.columns:
        # Calculate percentage change in churn rate
        monthly_churn['change_pct'] = monthly_churn['churn_rate_pct'].pct_change() * 100
    
    # Calculate average churn change trend from last 3 months
    recent_changes = monthly_churn['change_pct'].tail(3).dropna()
    if len(recent_changes) > 0:
        avg_churn_change_pct = float(recent_changes.mean())
    else:
        avg_churn_change_pct = 0.0  # No change if can't calculate
    
    if debug:
        print(f"[DEBUG] Average churn change trend: {avg_churn_change_pct:.2f}%")
        print(f"[DEBUG] Last month total users: {total_users[-1]}")
        print(f"[DEBUG] Last month churn rate: {monthly_churn['churn_rate_pct'].iloc[-1]:.2f}%")
    
    # Get last month's data
    last_month = monthly_churn['month'].max()
    last_total_users = total_users[-1]
    last_churn_rate_pct = float(monthly_churn['churn_rate_pct'].iloc[-1])
    
    # Generate future month labels
    future_month_labels = []
    for i in range(1, future_months + 1):
        next_month = last_month + pd.DateOffset(months=i)
        future_month_labels.append(str(next_month.strftime('%Y-%m')))
    
    all_months = months + future_month_labels
    
    # Calculate baseline predictions (without strategies)
    baseline_predictions = []
    current_total = last_total_users
    current_churn_rate = last_churn_rate_pct
    
    for i in range(future_months):
        # Predict churn rate based on trend with cap to prevent unrealistic compounding
        # Reduce trend impact to make baseline less aggressive
        change_in_pp = current_churn_rate * (avg_churn_change_pct / 100) * 0.3  # Scale down by 70%
        capped_change = min(change_in_pp, 2.0)  # Cap at 2 percentage points increase (reduced from 5)
        predicted_churn_rate = current_churn_rate + capped_change
        # Cap monthly churn rate at realistic maximum (25%)
        predicted_churn_rate = max(0, min(25, predicted_churn_rate))
        
        # Calculate predicted total users
        predicted_churned = current_total * predicted_churn_rate / 100
        predicted_total = current_total - predicted_churned
        
        baseline_predictions.append(int(max(0, predicted_total)))
        
        # Update for next iteration
        current_total = predicted_total
        current_churn_rate = predicted_churn_rate
    
    # Create mark points for historical percentage changes (BEFORE using in historical_series)
    mark_points = []
    if 'change' in monthly_churn.columns:
        changes = monthly_churn['change'].tolist()
        for i, change in enumerate(changes[1:], 1):  # Skip first (no change)
            if pd.notna(change):
                # Calculate percentage change in total users
                if i > 0 and total_users[i-1] > 0:
                    user_change_pct = ((total_users[i] - total_users[i-1]) / total_users[i-1]) * 100
                    mark_points.append({
                        "name": f"{'↑' if user_change_pct > 0 else '↓'} {abs(user_change_pct):.1f}%",
                        "coord": [i, int(total_users[i])],
                        "itemStyle": {"color": "#DC3545" if user_change_pct < 0 else "#28A745"}
                    })
    
    # Add marker for start of predictions
    if len(months) > 0:
        mark_points.append({
            "name": "Predictions Start",
            "coord": [len(months) - 1, int(total_users[-1])],
            "itemStyle": {"color": "#FF9800"},
            "symbol": "diamond",
            "symbolSize": 12
        })
    
    # Historical series (solid line) with mark points
    historical_series = {
        "name": "Historical Baseline",
        "type": "line",
        "data": total_users,  # Only historical data, no padding
        "itemStyle": {"color": "#5DADE2"},  # Cyan/light blue
        "lineStyle": {"width": 3, "type": "solid"},
        "smooth": True,
        "markPoint": {
            "data": mark_points,
            "label": {"show": True, "position": "top"}
        } if mark_points else None
    }
    # Remove markPoint if None to avoid errors
    if historical_series.get("markPoint") is None:
        del historical_series["markPoint"]
    
    # Baseline prediction series (dashed line, gray)
    # Connect from last historical point to predictions
    baseline_prediction_series = {
        "name": "Predicted Baseline",
        "type": "line",
        "data": [None] * (len(months) - 1) + [last_total_users] + baseline_predictions,
        "itemStyle": {"color": "#95A5A6"},  # Gray
        "lineStyle": {"width": 2, "type": "dashed"}
    }
    
    # Default strategies if none provided
    if strategies is None:
        strategies = []
    
    # Calculate strategy-modified predictions
    strategy_series = []
    strategy_color_map = {
        "Strategy for Calls": "#3498DB",  # Blue
        "Strategy for Transaction": "#2C3E50",  # Darker blue
        "All together": "#27AE60",  # Green
    }
    
    for strategy in strategies:
        reduction_pct = strategy['reduction_pct']
        strategy_name = strategy['name']
        
        # Calculate strategy predictions
        strategy_predictions = []
        current_total = last_total_users
        current_churn_rate = last_churn_rate_pct
        
        for i in range(future_months):
            # Predict churn rate based on trend with cap to prevent unrealistic compounding
            # Use same reduced trend as baseline
            change_in_pp = current_churn_rate * (avg_churn_change_pct / 100) * 0.3  # Scale down by 70%
            capped_change = min(change_in_pp, 2.0)  # Cap at 2 percentage points increase
            predicted_churn_rate = current_churn_rate + capped_change
            # Cap monthly churn rate at realistic maximum (25%)
            predicted_churn_rate = max(0, min(25, predicted_churn_rate))
            
            # Apply strategy reduction - 2% strategy = 1 percentage point reduction (subtle but noticeable)
            strategy_churn_rate = max(0, predicted_churn_rate - (reduction_pct / 2))
            
            # Calculate predicted total users with strategy
            strategy_churned = current_total * strategy_churn_rate / 100
            strategy_total = current_total - strategy_churned
            
            strategy_predictions.append(int(max(0, strategy_total)))
            
            # Update for next iteration
            current_total = strategy_total
            current_churn_rate = strategy_churn_rate
        
        # Get color for strategy
        color = strategy_color_map.get(strategy_name, "#E74C3C")
        
        # Connect strategy line from last historical point to predictions
        strategy_series.append({
            "name": strategy_name,
            "type": "line",
            "data": [None] * (len(months) - 1) + [last_total_users] + strategy_predictions,
            "itemStyle": {"color": color},
            "lineStyle": {"width": 2, "type": "dashed"}
        })
    
    # Combine all series
    all_series = [historical_series]
    if len(strategies) > 0:
        all_series.append(baseline_prediction_series)
        all_series.extend(strategy_series)
    
    # Build legend
    legend_data = ["Historical Baseline"]
    if len(strategies) > 0:
        legend_data.append("Predicted Baseline")
        legend_data.extend([s["name"] for s in strategy_series])
    
    return {
        "title": {
            "text": "Total Users Tendency",
            "left": "center",
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>{a}: {c}"
        },
        "legend": {
            "data": legend_data,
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
            "name": "Total Users",
            "axisLabel": {"formatter": "{value}"}
        },
        "series": all_series,
        "grid": {"left": "10%", "right": "10%", "bottom": "15%"}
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
            "textStyle": {"fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "{b}<br/>Count: {c}"
        },
        "xAxis": {
            "type": "category",
            "data": features,
            "axisLabel": {"rotate": 45}
        },
        "yAxis": {
            "type": "value",
            "name": "Count of Churned Users",
            "axisLabel": {"formatter": "{value}"}
        },
        "series": [{
            "name": "Count",
            "type": "bar",
            "data": bar_data,
            "itemStyle": {"color": "#E74C3C"}
        }],
        "grid": {"left": "10%", "right": "10%", "bottom": "20%"}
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
            # Calculate months range for slider
            # Get the number of months between min_date and max_date
            min_date_ts = pd.Timestamp(min_date)
            max_date_ts = pd.Timestamp(max_date)
            months_range = (max_date_ts.year - min_date_ts.year) * 12 + (max_date_ts.month - min_date_ts.month)
            
            # Ensure months_range is positive
            if months_range <= 0:
                months_range = 1  # Minimum 1 month range
            
            # Get saved range or use defaults
            saved_range = st.session_state.overview_time_filter
            if saved_range and len(saved_range) == 2:
                # Try to convert saved range to month indices
                try:
                    if hasattr(saved_range[0], '__sub__'):
                        saved_start = pd.Timestamp(saved_range[0])
                    elif isinstance(saved_range[0], str):
                        saved_start = pd.to_datetime(saved_range[0])
                    else:
                        saved_start = min_date_ts
                    
                    if hasattr(saved_range[1], '__sub__'):
                        saved_end = pd.Timestamp(saved_range[1])
                    elif isinstance(saved_range[1], str):
                        saved_end = pd.to_datetime(saved_range[1])
                    else:
                        saved_end = max_date_ts
                    
                    # Calculate month indices
                    default_start_months = (saved_start.year - min_date_ts.year) * 12 + (saved_start.month - min_date_ts.month)
                    default_end_months = (saved_end.year - min_date_ts.year) * 12 + (saved_end.month - min_date_ts.month)
                    
                    # Clamp values to valid range
                    default_start_months = max(0, min(default_start_months, months_range))
                    default_end_months = max(default_start_months, min(default_end_months, months_range))
                except Exception:
                    default_start_months = 0
                    default_end_months = months_range
            else:
                default_start_months = 0
                default_end_months = months_range
            
            # Create month-based slider
            months_range_slider = st.slider(
                "Select date range:",
                min_value=0,
                max_value=months_range,
                value=(default_start_months, default_end_months),
                key="overview_date_slider",
                help="Select start and end months to filter transaction data.",
                disabled=False  # Date filter can work with pre-processed data or user data date columns
            )
            
            # Convert month indices back to dates
            # Use pandas date offset for accurate month arithmetic
            # Start: first day of the selected start month
            start_timestamp = min_date_ts + pd.DateOffset(months=months_range_slider[0])
            start_date = date(start_timestamp.year, start_timestamp.month, 1)
            
            # End: last day of the selected end month
            end_timestamp = min_date_ts + pd.DateOffset(months=months_range_slider[1])
            # Get last day of the month
            if end_timestamp.month == 12:
                last_day = 31
            else:
                # Get first day of next month, subtract 1 day
                next_month = date(end_timestamp.year, end_timestamp.month + 1, 1)
                last_day = (next_month - timedelta(days=1)).day
            end_date = date(end_timestamp.year, end_timestamp.month, last_day)
            
            # Ensure dates don't exceed min_date/max_date bounds
            if start_date < min_date:
                start_date = min_date
            if end_date > max_date:
                end_date = max_date
            
            date_range = (start_date, end_date)
            st.session_state.overview_time_filter = date_range
            
            # Display selected date range with month info
            start_month_name = start_date.strftime('%Y-%m')
            end_month_name = end_date.strftime('%Y-%m')
            num_months = months_range_slider[1] - months_range_slider[0] + 1
            st.caption(f"Selected: {start_month_name} to {end_month_name} ({num_months} month{'s' if num_months != 1 else ''})")
            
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
            st.info("💡 You can try running 'python dashboard6.py --preprocess' manually to generate the data.")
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
        with st.spinner("🔄 Loading full transaction data for filtering..."):
            transaction_df_full, trans_error = load_transaction_data_for_filters(
                "ReferenceFiles/combined_transactions (1).csv"
            )
            if transaction_df_full is not None:
                transaction_df = transaction_df_full
                st.success(f"✓ Loaded {len(transaction_df):,} transactions for filtering")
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
    
    vertical_space(1)
    
    # ========== SIDE-BY-SIDE LAYOUT: MONTHLY TRENDS & GEOGRAPHIC DISTRIBUTION ==========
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
            
            # Note: has_filtered_transactions is already defined before KPI section
            
            # ========== LOAD MONTHLY CHURN ==========
            if filter_type == "state":
                # State filter ALWAYS requires recalculation from filtered transaction data
                if has_filtered_transactions:
                    with st.spinner("🔄 Calculating monthly churn from filtered transaction data (this may take a moment)..."):
                        try:
                            monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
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
                    with st.spinner("🔄 Calculating monthly churn from filtered transaction data..."):
                        try:
                            monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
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
                        with st.spinner("🔄 Calculating monthly churn from transaction data..."):
                            try:
                                monthly_churn = calculate_monthly_churn_from_transactions(transaction_df_filtered)
                                if monthly_churn is not None and len(monthly_churn) > 0:
                                    st.success("✓ Monthly churn calculated")
                            except Exception as e:
                                monthly_churn = None
                                st.error(f"❌ Could not calculate monthly churn: {str(e)}")
            
            # ========== LOAD MONTHLY METRICS (for Transactions and Avg Amount charts) ==========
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
                    with st.spinner("🔄 Calculating monthly metrics from filtered transaction data..."):
                        try:
                            monthly_metrics = aggregate_monthly_metrics(transaction_df_filtered)
                            # Add avg_amount_per_user if not present
                            if monthly_metrics is not None and len(monthly_metrics) > 0:
                                if 'avg_amount_per_user' not in monthly_metrics.columns:
                                    if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                                        monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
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
                        with st.spinner("🔄 Calculating monthly metrics from transaction data..."):
                            try:
                                monthly_metrics = aggregate_monthly_metrics(transaction_df_filtered)
                                # Add avg_amount_per_user if not present
                                if monthly_metrics is not None and len(monthly_metrics) > 0:
                                    if 'avg_amount_per_user' not in monthly_metrics.columns:
                                        if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                                            monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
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
    
    # RIGHT COLUMN: Geographic Distribution
    with col_risk:
            section_header("Geographic Distribution", "User concentration by Mexican state")
            
            # Metric selector for map
            map_metric = st.radio(
                "Map Metric:",
                options=["User Count", "Churn Rate", "Risk Percentage"],
                horizontal=True,
                key="map_metric_selector",
                help="Select which metric to display on the map"
            )
            
            vertical_space(1)
            
            # Generate and display map
            try:
                mexican_map = plot_mexican_state_map(
                    df_filtered,
                    metric=map_metric,
                    state_col='state'
                )
                st.plotly_chart(mexican_map, use_container_width=True)
            except Exception as e:
                error_message(f"Could not generate map: {str(e)}")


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
    
    # ========== CHURN TREND WITH ML PREDICTION ==========
    section_header("Churn Trend with ML Prediction", "Historical churn rates with predicted next month")
    
    # Load pre-processed monthly churn
    monthly_churn = load_preprocessed_monthly_churn()
    if monthly_churn is not None and len(monthly_churn) > 0:
        try:
            churn_trend_chart = plot_monthly_churn_with_ml_prediction(monthly_churn, df)
            chart_container(
                "Monthly Churn Rate with ML Prediction",
                churn_trend_chart,
                height=400,
                subtitle="Historical monthly churn rates with one predicted month from ML model"
            )
        except Exception as e:
            error_message(f"Could not generate churn trend chart: {str(e)}")
    else:
        info_message(
            "Churn trend data not available. "
            "Please run 'python dashboard6.py --preprocess' to generate pre-processed data."
        )
    
    vertical_space()
    divider()
    
    # ========== USER ANALYSIS - CHURN CAUSE ANALYSIS ==========
    section_header("User Analysis", "Primary churn drivers for at-risk users")
    
    # Diagnostic information display
    with st.expander("Diagnostic Information", expanded=False):
        st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Total Users:</strong> {len(df):,}</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Prediction Column:</strong> <code>{pred_col}</code></p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Probability Column:</strong> <code>{prob_col}</code></p>", unsafe_allow_html=True)
        
        if pred_col in df.columns:
            pred_dtype = df[pred_col].dtype
            st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Prediction Column Type:</strong> {pred_dtype}</p>", unsafe_allow_html=True)
            
            # Show value counts
            if df[pred_col].dtype == bool:
                true_count = (df[pred_col] == True).sum()
                false_count = (df[pred_col] == False).sum()
                st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>True (Churned):</strong> {true_count:,}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>False (Not Churned):</strong> {false_count:,}</p>", unsafe_allow_html=True)
            else:
                value_counts = df[pred_col].value_counts().head(10)
                st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Value Counts:</strong></p>", unsafe_allow_html=True)
                st.dataframe(value_counts, use_container_width=True)
            
            # Show unique values
            unique_vals = df[pred_col].unique()[:10]
            st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Unique Values (first 10):</strong> {list(unique_vals)}</p>", unsafe_allow_html=True)
        else:
            st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>ERROR:</strong> Prediction column not found in dataframe</p>", unsafe_allow_html=True)
        
        # Check feature availability
        required_features = ['share_tier', 'usertype', 'state', 'total_amount', 'total_trx']
        available_features = [f for f in required_features if f in df.columns]
        missing_features = [f for f in required_features if f not in df.columns]
        st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Available Features:</strong> {', '.join(available_features) if available_features else 'None'}</p>", unsafe_allow_html=True)
        if missing_features:
            st.markdown(f"<p style='color: {COLORS['secondary']};'><strong>Missing Features:</strong> {', '.join(missing_features)}</p>", unsafe_allow_html=True)
    
    # Filter churned users (predicted to churn) - handle multiple formats
    try:
        if pred_col not in df.columns:
            error_message(f"Prediction column '{pred_col}' not found in dataframe.")
            churned_df = pd.DataFrame()
        else:
            # Handle multiple prediction formats: bool, int (0/1), float (0.0/1.0)
            if df[pred_col].dtype == bool:
                churned_mask = df[pred_col] == True
            elif df[pred_col].dtype in [int, 'int64', 'int32', 'int16', 'int8']:
                churned_mask = (df[pred_col] == 1) | (df[pred_col] == True)
            elif df[pred_col].dtype in [float, 'float64', 'float32']:
                # Handle float: consider 1.0 as churned, 0.0 as not churned
                churned_mask = (df[pred_col] == 1.0) | (df[pred_col] == 1) | (df[pred_col] == True)
            else:
                # Try all possibilities for unknown types
                churned_mask = (df[pred_col] == 1) | (df[pred_col] == True) | (df[pred_col] == 1.0)
            
            churned_df = df[churned_mask].copy()
            
            # Debug output
            if len(churned_df) == 0:
                st.warning(f"⚠️ No churned users found using prediction column '{pred_col}'. Please check prediction values.")
        
    except Exception as e:
        error_message(f"Error filtering churned users: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        churned_df = pd.DataFrame()
    
    if len(churned_df) > 0:
        # Add risk category column based on probability - handle edge cases
        try:
            # Ensure probabilities are in valid range [0, 1]
            prob_values = churned_df[prob_col].clip(lower=0, upper=1)
            
            # Use include_lowest=True to handle exactly 0 values
            churned_df['risk_category'] = pd.cut(
                prob_values,
                bins=[0, 0.3, 0.6, 1.0],
                labels=['Low Risk', 'Medium Risk', 'High Risk'],
                include_lowest=True,
                duplicates='drop'
            )
            
            # Validate risk categories were created
            if churned_df['risk_category'].isna().all():
                error_message("Could not create risk categories. Probability values may be invalid.")
                churned_df['risk_category'] = 'Unknown'
        except Exception as e:
            error_message(f"Error creating risk categories: {str(e)}")
            churned_df['risk_category'] = 'Unknown'
        
        # Attribute each churned user to a primary feature
        try:
            with st.spinner("Analyzing churn causes..."):
                churned_df['primary_feature'] = attribute_churn_to_feature(churned_df, df, pred_col)
            
            # Validate attributions were created
            if churned_df['primary_feature'].isna().all() or len(churned_df['primary_feature'].unique()) == 0:
                error_message("Could not attribute churn causes. Feature data may be missing.")
                churned_df['primary_feature'] = 'Unknown'
        except Exception as e:
            error_message(f"Error attributing churn causes: {str(e)}")
            churned_df['primary_feature'] = 'Unknown'
        
        # Filter UI
        col_risk, col_tier = st.columns(2)
        
        with col_risk:
            try:
                # Always show all three risk categories, regardless of what's in churned_df
                risk_options = ["All", "Low Risk", "Medium Risk", "High Risk"]
                selected_risk = st.selectbox(
                    "Filter by Risk Category:",
                    options=risk_options,
                    key="churn_analysis_risk_filter",
                    help="Filter churned users by risk category"
                )
            except Exception as e:
                error_message(f"Error creating risk filter: {str(e)}")
                selected_risk = "All"
        
        with col_tier:
            try:
                if 'share_tier' in df.columns:  # Use full df, not churned_df
                    # Get all possible tiers from full dataset
                    all_tiers = sorted([t for t in df['share_tier'].dropna().unique().tolist() if pd.notna(t)])
                    tier_options = ["All"] + all_tiers
                    selected_tier = st.selectbox(
                        "Filter by Tier:",
                        options=tier_options,
                        key="churn_analysis_tier_filter",
                        help="Filter churned users by tier"
                    )
                else:
                    # Fallback: try churned_df if full df doesn't have it
                    if 'share_tier' in churned_df.columns:
                        tier_options = ["All"] + sorted([t for t in churned_df['share_tier'].dropna().unique().tolist() if pd.notna(t)])
                        selected_tier = st.selectbox(
                            "Filter by Tier:",
                            options=tier_options,
                            key="churn_analysis_tier_filter",
                            help="Filter churned users by tier"
                        )
                    else:
                        selected_tier = "All"
            except Exception as e:
                error_message(f"Error creating tier filter: {str(e)}")
                selected_tier = "All"
        
        # Apply filters
        try:
            filtered_churned = churned_df.copy()
            if selected_risk != "All":
                filtered_churned = filtered_churned[filtered_churned['risk_category'] == selected_risk]
            if selected_tier != "All" and 'share_tier' in filtered_churned.columns:
                filtered_churned = filtered_churned[filtered_churned['share_tier'] == selected_tier]
        except Exception as e:
            error_message(f"Error applying filters: {str(e)}")
            filtered_churned = churned_df.copy()
        
        # Display filtered counts
        st.caption(f"Showing {len(filtered_churned):,} churned users (from {len(churned_df):,} total)")
        
        # Generate chart - always try to display, even if empty
        try:
            # Validate primary_feature column exists
            if 'primary_feature' not in filtered_churned.columns:
                error_message("Primary feature column missing. Cannot generate chart.")
                # Show empty chart with message
                empty_chart = {
                    "title": {"text": "Churn Cause Analysis - No Data", "left": "center"},
                    "xAxis": {"type": "category", "data": []},
                    "yAxis": {"type": "value", "name": "Count"},
                    "series": [{"type": "bar", "data": []}]
                }
                chart_container(
                    "Churn Cause Analysis",
                    empty_chart,
                    height=400,
                    subtitle="Primary feature column missing. Please check attribution process."
                )
            elif len(filtered_churned) == 0:
                # Show empty chart with message
                empty_chart = {
                    "title": {"text": "Churn Cause Analysis - No Data", "left": "center"},
                    "xAxis": {"type": "category", "data": []},
                    "yAxis": {"type": "value", "name": "Count"},
                    "series": [{"type": "bar", "data": []}]
                }
                chart_container(
                    "Churn Cause Analysis",
                    empty_chart,
                    height=400,
                    subtitle="No churned users match the selected filters. Please adjust your filter selections."
                )
                info_message("No churned users match the selected filters. Please adjust your filter selections.")
            else:
                # Check if all attributions are 'Unknown'
                if 'primary_feature' in filtered_churned.columns:
                    unique_features = filtered_churned['primary_feature'].dropna().unique()
                    if len(unique_features) == 0 or (len(unique_features) == 1 and 'Unknown' in unique_features):
                        warning_message("⚠️ All churned users were attributed as 'Unknown'. This may indicate missing feature data.")
                
                churn_cause_chart = plot_churn_cause_analysis(filtered_churned, debug=True)
                chart_container(
                    "Churn Cause Analysis",
                    churn_cause_chart,
                    height=400,
                    subtitle="Primary feature driving churn for filtered users"
                )
        except Exception as e:
            error_message(f"Could not generate churn cause analysis: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            # Show empty chart even on error
            empty_chart = {
                "title": {"text": "Churn Cause Analysis - Error", "left": "center"},
                "xAxis": {"type": "category", "data": []},
                "yAxis": {"type": "value", "name": "Count"},
                "series": [{"type": "bar", "data": []}]
            }
            chart_container(
                "Churn Cause Analysis",
                empty_chart,
                height=400,
                subtitle=f"Error generating chart: {str(e)}"
            )
    else:
        # No churned users - show empty chart with message
        info_message("No churned users found in the dataset. Churn cause analysis requires users with churn predictions.")
        empty_chart = {
            "title": {"text": "Churn Cause Analysis - No Churned Users", "left": "center"},
            "xAxis": {"type": "category", "data": []},
            "yAxis": {"type": "value", "name": "Count"},
            "series": [{"type": "bar", "data": []}]
        }
        chart_container(
            "Churn Cause Analysis",
            empty_chart,
            height=400,
            subtitle="No churned users found. Please check prediction column values."
        )
    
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
    - Strategy cards on the left with percentages and descriptions
    - Churn tendency line chart on the right showing historical data and strategy projections
    - Interactive strategy selection
    """
    page_header("Predictions & Scenarios", "STRATEGY FOR CHURN RISK BY TIER")
    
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
    
    # Strategy selection checkboxes (will be in cards)
    strategy_calls_selected = st.session_state.get('strategy_calls_selected', False)
    strategy_transaction_selected = st.session_state.get('strategy_transaction_selected', False)
    
    # Calculate combined effect
    combined_pct = 0
    if strategy_calls_selected and strategy_transaction_selected:
        combined_pct = STRATEGY_CALLS_PCT + STRATEGY_TRANSACTION_PCT  # Additive
    elif strategy_calls_selected:
        combined_pct = STRATEGY_CALLS_PCT
    elif strategy_transaction_selected:
        combined_pct = STRATEGY_TRANSACTION_PCT
    
    # Forecast horizon selector
    forecast_horizon = st.selectbox(
        "Forecast Horizon (Months)",
        [3, 6, 12],
        index=1,
        key='strategy_forecast_horizon',
        help="How many months to forecast into the future"
    )
    
    vertical_space()
    
    # Two-column layout: Cards on left, Chart on right
    col_left, col_right = st.columns([1, 2])  # 33% left, 67% right
    
    with col_left:
        st.markdown("### Strategy Cards")
        vertical_space(1)
        
        # Risk Card (always shown, not selectable)
        strategy_card(
            percentage=f"{int(risk_percentage)}%",
            title="At risk filtered by",
            badge_text="Tier Filter" if tier_filter_active else None,
            color=COLORS['danger'],  # Red
            bar_percentage=min(risk_percentage, 100),
            clickable=False
        )
        
        vertical_space(1)
        
        # Strategy for Calls - with checkbox
        col_check_calls, col_card_calls = st.columns([0.1, 0.9])
        with col_check_calls:
            calls_key = "strategy_calls_checkbox"
            strategy_calls_checked = st.checkbox(
                " ",
                value=strategy_calls_selected,
                key=calls_key,
                label_visibility="collapsed"
            )
            if strategy_calls_checked != strategy_calls_selected:
                st.session_state.strategy_calls_selected = strategy_calls_checked
                st.rerun()
        
        with col_card_calls:
            strategy_card(
                percentage=f"+{STRATEGY_CALLS_PCT}%",
                title="Strategy for Calls",
                color=COLORS['info'],  # Blue
                bar_percentage=STRATEGY_CALLS_PCT * 5,  # Scale for visual bar (2% = 10% bar)
                clickable=True
            )
        
        vertical_space(1)
        
        # Strategy for Transaction - with checkbox
        col_check_trans, col_card_trans = st.columns([0.1, 0.9])
        with col_check_trans:
            transaction_key = "strategy_transaction_checkbox"
            strategy_transaction_checked = st.checkbox(
                " ",
                value=strategy_transaction_selected,
                key=transaction_key,
                label_visibility="collapsed"
            )
            if strategy_transaction_checked != strategy_transaction_selected:
                st.session_state.strategy_transaction_selected = strategy_transaction_checked
                st.rerun()
        
        with col_card_trans:
            strategy_card(
                percentage=f"+{STRATEGY_TRANSACTION_PCT}%",
                title="Strategy for Transaction",
                color="#2C3E50",  # Darker blue
                bar_percentage=STRATEGY_TRANSACTION_PCT * 5,  # Scale for visual bar
                clickable=True
            )
        
        # All Together (only show if at least one strategy selected)
        if combined_pct > 0:
            vertical_space(1)
            strategy_card(
                percentage=f"+{combined_pct}%",
                title="All together",
                color=COLORS['success'],  # Green
                bar_percentage=combined_pct * 5,  # Scale for visual bar
                clickable=True
            )
    
    with col_right:
        # Load pre-processed monthly churn for predictions
        monthly_churn = load_preprocessed_monthly_churn()
        if monthly_churn is not None and len(monthly_churn) > 0:
            try:
                # Build strategies list from selected strategies
                # Note: reduction_pct should be positive - it represents churn reduction (improvement)
                strategies_list = []
                
                if strategy_calls_selected:
                    strategies_list.append({
                        "name": "Strategy for Calls",
                        "reduction_pct": STRATEGY_CALLS_PCT  # Positive = reduction in churn = improvement
                    })
                
                if strategy_transaction_selected:
                    strategies_list.append({
                        "name": "Strategy for Transaction",
                        "reduction_pct": STRATEGY_TRANSACTION_PCT  # Positive = reduction in churn = improvement
                    })
                
                if combined_pct > 0 and len(strategies_list) > 1:
                    strategies_list.append({
                        "name": "All together",
                        "reduction_pct": combined_pct  # Positive = reduction in churn = improvement
                    })
                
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
                
                chart_container(
                    "CHURN",
                    strategy_chart,
                    height=500,
                    subtitle="Line tendency describing the application for each strategy"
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
        # This will be called by Streamlit when running: streamlit run dashboard6.py
        main()

