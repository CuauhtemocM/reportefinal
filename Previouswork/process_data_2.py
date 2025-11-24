"""
Data Preprocessing Script for Churn Risk Dashboard

This script pre-processes heavy computations that take a long time:
- Monthly churn calculations from transaction data
- Current churn status for all users
- Monthly aggregated metrics

Run this script when:
- You have new transaction data
- You want to update the pre-computed metrics
- The dashboard is running slowly

Output: Saves pre-processed data to processed_data/ folder

Author: Churn Risk Dashboard Team
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

# Import our modules
from src.data_loader import (
    load_transaction_data,
    calculate_monthly_churn_from_transactions,
    calculate_current_churn_status,
    aggregate_monthly_metrics,
    load_user_data
)

# ============================================================================
# CONFIGURATION
# ============================================================================

PROCESSED_DATA_DIR = Path("processed_data")
TRANSACTION_FILE = "ReferenceFiles/combined_transactions (1).csv"
USER_FILE = "ReferenceFiles/pase_integrada (3).csv"

# ============================================================================
# MAIN PROCESSING FUNCTIONS
# ============================================================================

def process_monthly_churn(transaction_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate monthly churn rates from transaction data.
    
    This is the HEAVY computation that takes time.
    """
    print("\n" + "="*70)
    print("STEP 1: Calculating Monthly Churn Rates")
    print("="*70)
    
    start_time = datetime.now()
    monthly_churn = calculate_monthly_churn_from_transactions(transaction_df)
    elapsed = (datetime.now() - start_time).total_seconds()
    
    if len(monthly_churn) > 0:
        print(f"[OK] Calculated churn for {len(monthly_churn)} months in {elapsed:.2f} seconds")
        print(f"[INFO] Date range: {monthly_churn['month'].min()} to {monthly_churn['month'].max()}")
        print(f"[INFO] Churn rates range: {monthly_churn['churn_rate_pct'].min():.2f}% to {monthly_churn['churn_rate_pct'].max():.2f}%")
    else:
        print("[WARNING] No monthly churn data calculated")
    
    return monthly_churn


def process_current_churn_status(user_df: pd.DataFrame, transaction_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate current churn status for all users.
    
    This can be slow if calculating from transaction data.
    """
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
    
    return churn_status


def process_monthly_metrics(transaction_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate monthly aggregated metrics (transactions, amounts, etc.).
    """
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
    
    return monthly_metrics


def save_processed_data(
    monthly_churn: pd.DataFrame,
    churn_status: pd.DataFrame,
    monthly_metrics: pd.DataFrame
) -> None:
    """
    Save all pre-processed data to CSV files.
    """
    print("\n" + "="*70)
    print("STEP 4: Saving Pre-processed Data")
    print("="*70)
    
    # Create directory if it doesn't exist
    PROCESSED_DATA_DIR.mkdir(exist_ok=True)
    
    # Save monthly churn
    if len(monthly_churn) > 0:
        churn_file = PROCESSED_DATA_DIR / "monthly_churn.csv"
        monthly_churn.to_csv(churn_file, index=False)
        print(f"[OK] Saved monthly churn to: {churn_file}")
        print(f"     Rows: {len(monthly_churn):,}, Columns: {len(monthly_churn.columns)}")
    else:
        print("[WARNING] No monthly churn data to save")
    
    # Save churn status
    if len(churn_status) > 0 and 'churn' in churn_status.columns:
        status_file = PROCESSED_DATA_DIR / "current_churn_status.csv"
        churn_status.to_csv(status_file, index=False)
        print(f"[OK] Saved churn status to: {status_file}")
        print(f"     Rows: {len(churn_status):,}, Columns: {len(churn_status.columns)}")
    else:
        print("[WARNING] No churn status data to save")
    
    # Save monthly metrics
    if len(monthly_metrics) > 0:
        metrics_file = PROCESSED_DATA_DIR / "monthly_metrics.csv"
        monthly_metrics.to_csv(metrics_file, index=False)
        print(f"[OK] Saved monthly metrics to: {metrics_file}")
        print(f"     Rows: {len(monthly_metrics):,}, Columns: {len(monthly_metrics.columns)}")
    else:
        print("[WARNING] No monthly metrics data to save")
    
    print("\n" + "="*70)
    print("[SUCCESS] All pre-processed data saved!")
    print("="*70)
    print(f"\nYou can now run: streamlit run dashboard2.py")
    print("The dashboard will load pre-processed data (much faster!)\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("\n" + "="*70)
    print("DATA PRE-PROCESSING SCRIPT")
    print("="*70)
    print("\nThis script pre-processes heavy computations for the dashboard.")
    print("It may take several minutes depending on data size.\n")
    
    # Check if files exist
    transaction_path = Path(TRANSACTION_FILE)
    user_path = Path(USER_FILE)
    
    if not transaction_path.exists():
        print(f"[ERROR] Transaction file not found: {TRANSACTION_FILE}")
        sys.exit(1)
    
    if not user_path.exists():
        print(f"[ERROR] User file not found: {USER_FILE}")
        sys.exit(1)
    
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
        sys.exit(1)
    
    print(f"\n[2/2] Loading user data from: {USER_FILE}")
    try:
        user_df = load_user_data(USER_FILE)
        print(f"[OK] Loaded {len(user_df):,} users")
    except Exception as e:
        print(f"[ERROR] Failed to load user data: {str(e)}")
        sys.exit(1)
    
    # Process data
    print("\n" + "="*70)
    print("PROCESSING DATA")
    print("="*70)
    print("\nThis will take several minutes. Please be patient...\n")
    
    # Step 1: Monthly churn
    monthly_churn = process_monthly_churn(transaction_df)
    
    # Step 2: Current churn status
    churn_status = process_current_churn_status(user_df, transaction_df)
    
    # Step 3: Monthly metrics
    monthly_metrics = process_monthly_metrics(transaction_df)
    
    # Add avg_amount_per_user if not present
    if len(monthly_metrics) > 0:
        if 'avg_amount_per_user' not in monthly_metrics.columns:
            if 'total_amount' in monthly_metrics.columns and 'unique_users' in monthly_metrics.columns:
                monthly_metrics['avg_amount_per_user'] = monthly_metrics['total_amount'] / monthly_metrics['unique_users']
    
    # Save everything
    save_processed_data(monthly_churn, churn_status, monthly_metrics)
    
    print("\n[SUCCESS] Pre-processing complete!")
    print("\nNext steps:")
    print("  1. Run: streamlit run dashboard2.py")
    print("  2. The dashboard will load pre-processed data (much faster)")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()

