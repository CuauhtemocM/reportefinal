"""
Data Loader Module for Churn Risk Dashboard

This module handles:
- Loading user and transaction data
- Data validation and cleaning
- Feature engineering and selection
- Feature transformation (matching training pipeline)
- Dashboard metrics aggregation
- Serialization of transformers and processed data

Author: Churn Risk Dashboard Team
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Union
import warnings
from sklearn.preprocessing import PowerTransformer

# ============================================================================
# SECTION 1: CONSTANTS
# ============================================================================

# Feature definitions (matching training pipeline)
NUM_VARS = ["total_amount", "total_trx", "llamadas_cc", "aht_promedio_cc"]

CAT_VARS = [
    "share_tier",
    "antiguedad_categoria", 
    "usertype",
    "gender",
    "occupation",
    "creationflow"
]

# Required columns for user data
REQUIRED_USER_COLS = [
    'id_user',
    'creationflow', 
    'gender',
    'occupation',
    'state',
    'stateofbirth',
    'usertype',
    'userchannel',
    'antiguedad_categoria',
    'share_tier',
    'age',
    'qualification',
    'antiguedad_cliente_days',
    'total_trx',
    'total_amount',
    'trx_share_global',
    'trx_share_global_avg',
    'total_trx_vs_avg_pct',
    'llamadas_cc',
    'minutos_cc',
    'aht_promedio_cc',
    'avg_days_between_trx',
    'contact_incidents_total',
    'contact_incidents_cancel_claim'
]

# Required columns for transaction data
REQUIRED_TRANSACTION_COLS = ['fechaf', 'evento2', 'trnx', 'amount', 'id_user']

# Optional columns (may or may not be present)
OPTIONAL_USER_COLS = [
    'churn',
    'first_transaction_date',
    'last_transaction_date',
    'second_last',
    'days_last_to_global_last',
    'gap_last_2',
    'max_dias_inactividad'
]


# ============================================================================
# SECTION 2: FILE I/O FUNCTIONS
# ============================================================================

def load_file_smart(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Intelligently load CSV or Parquet files with error handling.
    
    Args:
        file_path: Path to file (CSV or Parquet)
        
    Returns:
        pd.DataFrame: Loaded data
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is unsupported
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    suffix = file_path.suffix.lower()
    
    try:
        if suffix == '.csv':
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    print(f"[OK] Loaded CSV file with {encoding} encoding: {len(df):,} rows")
                    return df
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"Could not decode CSV file with any standard encoding")
            
        elif suffix in ['.parquet', '.pq']:
            df = pd.read_parquet(file_path)
            print(f"[OK] Loaded Parquet file: {len(df):,} rows")
            return df
            
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .parquet")
            
    except Exception as e:
        raise RuntimeError(f"Error loading file {file_path}: {str(e)}")


def load_user_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load user/client data from CSV or Parquet file.
    
    Args:
        file_path: Path to user data file
        
    Returns:
        pd.DataFrame: User data
    """
    df = load_file_smart(file_path)
    print(f"  -> Shape: {df.shape}")
    print(f"  -> Columns: {df.columns.tolist()}")
    return df


def load_transaction_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load transaction history data from CSV or Parquet file.
    
    Args:
        file_path: Path to transaction data file
        
    Returns:
        pd.DataFrame: Transaction data
    """
    df = load_file_smart(file_path)
    
    # Convert date column to datetime if present
    if 'fechaf' in df.columns:
        df['fechaf'] = pd.to_datetime(df['fechaf'], errors='coerce')
    
    print(f"  -> Shape: {df.shape}")
    print(f"  -> Date range: {df['fechaf'].min()} to {df['fechaf'].max()}" if 'fechaf' in df.columns else "")
    
    return df


# ============================================================================
# SECTION 3: VALIDATION FUNCTIONS
# ============================================================================

def validate_schema(
    df: pd.DataFrame,
    required_columns: List[str],
    dataset_name: str = "Dataset"
) -> Tuple[bool, List[str]]:
    """
    Validate that DataFrame contains required columns.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        dataset_name: Name for error messages
        
    Returns:
        Tuple of (is_valid, missing_columns)
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        print(f"[WARNING] {dataset_name} validation failed!")
        print(f"   Missing columns: {missing_cols}")
        return False, missing_cols
    
    print(f"[OK] {dataset_name} schema validated")
    return True, []


def validate_user_data(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    """
    Validate user data for reasonable ranges and data types.
    
    Args:
        df: User DataFrame
        strict: If True, raise errors. If False, just warn.
        
    Returns:
        pd.DataFrame: Validated (and possibly corrected) DataFrame
    """
    issues = []
    
    # Check age
    if 'age' in df.columns:
        invalid_age = df['age'].notna() & ((df['age'] < 0) | (df['age'] > 120))
        if invalid_age.any():
            issues.append(f"Invalid age values: {invalid_age.sum()} rows")
            df.loc[invalid_age, 'age'] = df['age'].median()
    
    # Check total_amount
    if 'total_amount' in df.columns:
        invalid_amount = df['total_amount'].notna() & (df['total_amount'] < 0)
        if invalid_amount.any():
            issues.append(f"Negative total_amount: {invalid_amount.sum()} rows")
            df.loc[invalid_amount, 'total_amount'] = 0
    
    # Check total_trx
    if 'total_trx' in df.columns:
        invalid_trx = df['total_trx'].notna() & (df['total_trx'] < 0)
        if invalid_trx.any():
            issues.append(f"Negative total_trx: {invalid_trx.sum()} rows")
            df.loc[invalid_trx, 'total_trx'] = 0
    
    if issues:
        message = "Data validation issues found:\n  - " + "\n  - ".join(issues)
        if strict:
            raise ValueError(message)
        else:
            print(f"[WARNING] {message}")
            print("   -> Issues automatically corrected")
    else:
        print("[OK] Data validation passed")
    
    return df


# ============================================================================
# SECTION 4: CLEANING & MISSING VALUE HANDLING
# ============================================================================

def handle_missing_values(
    df: pd.DataFrame,
    num_vars: List[str] = NUM_VARS,
    cat_vars: List[str] = CAT_VARS,
    strategy: str = 'smart'
) -> pd.DataFrame:
    """
    Handle missing values in features for inference.
    
    For inference, we fill missing values rather than dropping rows,
    so we can make predictions on all available users.
    
    Args:
        df: DataFrame with potential missing values
        num_vars: List of numerical variable names
        cat_vars: List of categorical variable names
        strategy: 'smart' (default), 'drop', or 'fill'
        
    Returns:
        pd.DataFrame: DataFrame with handled missing values
    """
    df = df.copy()
    
    if strategy == 'drop':
        # Drop rows with missing values (use for training validation)
        original_len = len(df)
        all_vars = num_vars + cat_vars
        available_vars = [v for v in all_vars if v in df.columns]
        df = df.dropna(subset=available_vars)
        dropped = original_len - len(df)
        if dropped > 0:
            print(f"[WARNING] Dropped {dropped:,} rows with missing values")
        return df
    
    elif strategy in ['smart', 'fill']:
        # Fill missing values intelligently
        missing_report = []
        
        # Handle numerical variables
        for var in num_vars:
            if var in df.columns:
                missing_count = df[var].isna().sum()
                if missing_count > 0:
                    # Use 0 for counts/amounts, median for other numerics
                    if var in ['total_trx', 'llamadas_cc']:
                        df[var].fillna(0, inplace=True)
                        missing_report.append(f"{var}: {missing_count} -> filled with 0")
                    else:
                        fill_value = df[var].median() if df[var].notna().any() else 0
                        df[var].fillna(fill_value, inplace=True)
                        missing_report.append(f"{var}: {missing_count} -> filled with median")
        
        # Handle categorical variables
        for var in cat_vars:
            if var in df.columns:
                missing_count = df[var].isna().sum()
                if missing_count > 0:
                    df[var] = df[var].fillna('Unknown')
                    missing_report.append(f"{var}: {missing_count} -> filled with 'Unknown'")
        
        if missing_report:
            print(f"[INFO] Handled missing values:")
            for report in missing_report:
                print(f"   - {report}")
        else:
            print("[OK] No missing values found")
        
        return df
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ============================================================================
# SECTION 5: FEATURE ENGINEERING & SELECTION
# ============================================================================

def select_features(
    df: pd.DataFrame,
    include_target: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.Series]]:
    """
    Select features for modeling (matching training pipeline).
    
    Args:
        df: Full DataFrame
        include_target: If True, also return target variable (churn)
        
    Returns:
        If include_target=False: X (features only)
        If include_target=True: (X, y) tuple
    """
    # Select features
    all_features = NUM_VARS + CAT_VARS
    available_features = [f for f in all_features if f in df.columns]
    missing_features = [f for f in all_features if f not in df.columns]
    
    if missing_features:
        print(f"[WARNING] Missing features (will be created as zeros/Unknown): {missing_features}")
        # Create missing features
        for feat in missing_features:
            if feat in NUM_VARS:
                df[feat] = 0
            else:
                df[feat] = 'Unknown'
    
    X = df[NUM_VARS + CAT_VARS].copy()
    
    print(f"[OK] Selected {len(all_features)} features:")
    print(f"   - {len(NUM_VARS)} numerical: {NUM_VARS}")
    print(f"   - {len(CAT_VARS)} categorical: {CAT_VARS}")
    
    if include_target:
        if 'churn' not in df.columns:
            raise ValueError("Target variable 'churn' not found in DataFrame")
        y = df['churn'].copy()
        return X, y
    
    return X


def encode_categorical_features(
    df: pd.DataFrame,
    cat_vars: List[str] = CAT_VARS,
    drop_first: bool = True
) -> pd.DataFrame:
    """
    One-hot encode categorical variables.
    
    Args:
        df: DataFrame with categorical variables
        cat_vars: List of categorical variable names
        drop_first: Drop first category to avoid multicollinearity
        
    Returns:
        pd.DataFrame: Encoded DataFrame
    """
    print(f"[PROCESSING] Encoding {len(cat_vars)} categorical variables...")
    
    # Check which cat vars exist
    existing_cat_vars = [v for v in cat_vars if v in df.columns]
    
    if not existing_cat_vars:
        print("[WARNING] No categorical variables to encode")
        return df
    
    # One-hot encode
    df_encoded = pd.get_dummies(
        df,
        columns=existing_cat_vars,
        drop_first=drop_first,
        dtype='uint8'
    )
    
    original_cols = len(df.columns)
    new_cols = len(df_encoded.columns)
    
    print(f"[OK] Encoding complete: {original_cols} -> {new_cols} columns")
    
    return df_encoded


# ============================================================================
# SECTION 6: FEATURE TRANSFORMATION
# ============================================================================

def transform_numerical_features(
    df: pd.DataFrame,
    num_vars: List[str] = NUM_VARS,
    transformer: Optional[PowerTransformer] = None,
    fit: bool = False
) -> Tuple[pd.DataFrame, PowerTransformer]:
    """
    Apply Yeo-Johnson power transformation to numerical features.
    
    This matches the exact transformation used during model training.
    
    Args:
        df: DataFrame with numerical features
        num_vars: List of numerical variable names
        transformer: Pre-fitted transformer (for inference)
        fit: If True, fit new transformer. If False, use provided transformer.
        
    Returns:
        Tuple of (transformed_df, transformer)
    """
    df = df.copy()
    
    # Check which numerical vars exist in df
    existing_num_vars = [v for v in num_vars if v in df.columns]
    
    if not existing_num_vars:
        print("[WARNING] No numerical variables to transform")
        return df, transformer
    
    if fit:
        # Fit new transformer (for training)
        print(f"[PROCESSING] Fitting PowerTransformer on {len(existing_num_vars)} numerical features...")
        transformer = PowerTransformer(method='yeo-johnson', standardize=True)
        df[existing_num_vars] = transformer.fit_transform(df[existing_num_vars])
        print("[OK] Transformer fitted and applied")
    else:
        # Use existing transformer (for inference)
        if transformer is None:
            raise ValueError("Must provide transformer for inference (fit=False)")
        print(f"[PROCESSING] Applying pre-fitted PowerTransformer...")
        df[existing_num_vars] = transformer.transform(df[existing_num_vars])
        print("[OK] Transformation applied")
    
    return df, transformer


def align_features_with_model(
    df: pd.DataFrame,
    expected_features: List[str]
) -> pd.DataFrame:
    """
    Align DataFrame columns with model's expected features.
    
    This ensures that:
    1. All expected features are present (add missing with 0s)
    2. No extra features exist (drop unexpected)
    3. Features are in the correct order
    
    Args:
        df: DataFrame with encoded features
        expected_features: List of feature names the model expects
        
    Returns:
        pd.DataFrame: Aligned DataFrame
    """
    df = df.copy()
    
    # Add missing columns with 0s
    missing_cols = set(expected_features) - set(df.columns)
    if missing_cols:
        print(f"[INFO] Adding {len(missing_cols)} missing features (filled with 0)")
        for col in missing_cols:
            df[col] = 0
    
    # Drop extra columns
    extra_cols = set(df.columns) - set(expected_features)
    if extra_cols:
        print(f"[INFO] Dropping {len(extra_cols)} unexpected features")
        df = df.drop(columns=list(extra_cols))
    
    # Reorder columns to match expected order
    df = df[expected_features]
    
    print(f"[OK] Features aligned: {df.shape[1]} features in correct order")
    
    return df


def prepare_for_inference(
    df: pd.DataFrame,
    transformer: PowerTransformer,
    expected_features: Optional[List[str]] = None,
    return_feature_names: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, List[str]]]:
    """
    Full pipeline: select, encode, transform features for inference.
    
    Args:
        df: Raw user DataFrame
        transformer: Pre-fitted PowerTransformer
        expected_features: List of features the model expects (for alignment)
        return_feature_names: If True, return feature names too
        
    Returns:
        DataFrame ready for model prediction
        (and optionally list of feature names)
    """
    print("\n" + "="*60)
    print("PREPARING DATA FOR INFERENCE")
    print("="*60)
    
    # Step 1: Validate and clean
    df = validate_user_data(df, strict=False)
    
    # Step 2: Select features
    X = select_features(df, include_target=False)
    
    # Step 3: Handle missing values
    X = handle_missing_values(X, strategy='smart')
    
    # Step 4: Encode categorical features
    X_encoded = encode_categorical_features(X, cat_vars=CAT_VARS, drop_first=True)
    
    # Step 5: Transform numerical features
    X_transformed, _ = transform_numerical_features(
        X_encoded,
        num_vars=NUM_VARS,
        transformer=transformer,
        fit=False
    )
    
    # Step 6: Align features with model expectations (if provided)
    if expected_features is not None:
        X_transformed = align_features_with_model(X_transformed, expected_features)
    
    print("="*60)
    print(f"[OK] INFERENCE DATA READY: {X_transformed.shape}")
    print("="*60 + "\n")
    
    if return_feature_names:
        return X_transformed, X_transformed.columns.tolist()
    
    return X_transformed


# ============================================================================
# SECTION 7: TRAINING PIPELINE
# ============================================================================

def prepare_training_data(
    df: pd.DataFrame,
    return_transformer: bool = True
) -> Union[Tuple[pd.DataFrame, pd.Series], 
           Tuple[pd.DataFrame, pd.Series, PowerTransformer, List[str]]]:
    """
    Full pipeline for preparing training data.
    
    Args:
        df: Raw user DataFrame with 'churn' column
        return_transformer: If True, return transformer and feature names
        
    Returns:
        (X, y) or (X, y, transformer, feature_names)
    """
    print("\n" + "="*60)
    print("PREPARING DATA FOR TRAINING")
    print("="*60)
    
    # Step 1: Validate
    df = validate_user_data(df, strict=False)
    
    # Step 2: Select features
    X, y = select_features(df, include_target=True)
    
    # Step 3: Handle missing values (drop for training)
    combined = pd.concat([X, y], axis=1)
    combined = handle_missing_values(combined, strategy='drop')
    X = combined[NUM_VARS + CAT_VARS]
    y = combined['churn']
    
    # Step 4: Encode categorical
    X_encoded = encode_categorical_features(X, cat_vars=CAT_VARS, drop_first=True)
    
    # Step 5: Transform numerical (fit new transformer)
    X_transformed, transformer = transform_numerical_features(
        X_encoded,
        num_vars=NUM_VARS,
        transformer=None,
        fit=True
    )
    
    print("="*60)
    print(f"[OK] TRAINING DATA READY: X={X_transformed.shape}, y={y.shape}")
    print("="*60 + "\n")
    
    if return_transformer:
        return X_transformed, y, transformer, X_transformed.columns.tolist()
    
    return X_transformed, y


# ============================================================================
# SECTION 8: DASHBOARD-SPECIFIC UTILITIES
# ============================================================================

def aggregate_monthly_metrics(transaction_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction data by month for dashboard time-series plots.
    
    Args:
        transaction_df: Transaction DataFrame with 'fechaf', 'amount', 'id_user'
        
    Returns:
        pd.DataFrame: Monthly aggregated metrics
    """
    print("[DASHBOARD] Aggregating monthly metrics...")
    
    if 'fechaf' not in transaction_df.columns:
        raise ValueError("Transaction data must have 'fechaf' column")
    
    # Ensure fechaf is datetime (may already be converted, but ensure it)
    if transaction_df['fechaf'].dtype != 'datetime64[ns]':
        transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
    
    # Extract year-month
    transaction_df['year_month'] = transaction_df['fechaf'].dt.to_period('M')
    
    # Aggregate by month
    monthly = transaction_df.groupby('year_month').agg({
        'id_user': 'nunique',  # Unique users
        'trnx': 'count',        # Total transactions
        'amount': 'sum'         # Total amount
    }).reset_index()
    
    monthly.columns = ['month', 'unique_users', 'total_transactions', 'total_amount']
    monthly['month'] = monthly['month'].dt.to_timestamp()
    
    print(f"[OK] Aggregated {len(monthly)} months of data")
    
    return monthly


def calculate_churn_stats(user_df: pd.DataFrame) -> Dict[str, any]:
    """
    Calculate churn statistics for dashboard KPI cards.
    
    Args:
        user_df: User DataFrame with 'churn' column (and optionally predictions)
        
    Returns:
        Dict: Churn statistics
    """
    print("[DASHBOARD] Calculating churn statistics...")
    
    stats = {}
    
    # Overall churn rate
    if 'churn' in user_df.columns:
        stats['overall_churn_rate'] = user_df['churn'].mean()
        stats['churned_users'] = user_df['churn'].sum()
        stats['total_users'] = len(user_df)
        stats['active_users'] = len(user_df) - user_df['churn'].sum()
    
    # Churn by tier
    if 'share_tier' in user_df.columns and 'churn' in user_df.columns:
        stats['churn_by_tier'] = user_df.groupby('share_tier')['churn'].agg([
            ('count', 'count'),
            ('churn_count', 'sum'),
            ('churn_rate', 'mean')
        ]).to_dict('index')
    
    # Churn by gender
    if 'gender' in user_df.columns and 'churn' in user_df.columns:
        stats['churn_by_gender'] = user_df.groupby('gender')['churn'].mean().to_dict()
    
    # Churn by usertype
    if 'usertype' in user_df.columns and 'churn' in user_df.columns:
        stats['churn_by_usertype'] = user_df.groupby('usertype')['churn'].mean().to_dict()
    
    print(f"[OK] Calculated churn statistics")
    
    return stats


def calculate_monthly_churn_from_transactions(transaction_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate monthly churn rates from transaction data using 42-day inactivity threshold.
    
    This matches the methodology from actividad6.ipynb Cell 16:
    - For each month end, calculate how many users were churned at that point
    - Churn = user has > 42 days of inactivity from month end
    
    Args:
        transaction_df: Transaction DataFrame with 'fechaf' and 'id_user' columns
        
    Returns:
        pd.DataFrame: Monthly churn data with columns: month, churned_users, total_users, churn_rate_pct
    """
    print("[DASHBOARD] Calculating monthly churn from transactions...")
    
    if 'fechaf' not in transaction_df.columns or 'id_user' not in transaction_df.columns:
        raise ValueError("Transaction data must have 'fechaf' and 'id_user' columns")
    
    # Ensure fechaf is datetime
    transaction_df = transaction_df.copy()
    
    # Convert fechaf to datetime (may already be converted, but ensure it)
    transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
    
    # Validate that we have valid dates
    valid_dates = transaction_df['fechaf'].notna()
    if valid_dates.sum() == 0:
        print("[WARNING] No valid dates found after conversion. Check date format in CSV.")
        print(f"[DEBUG] Sample of fechaf values: {transaction_df['fechaf'].head(10).tolist()}")
        return pd.DataFrame(columns=['month', 'churned_users', 'total_users', 'churn_rate_pct'])
    
    print(f"[DEBUG] Valid dates: {valid_dates.sum():,} out of {len(transaction_df):,}")
    
    # Get the global last transaction date
    global_last = transaction_df['fechaf'].max()
    first_date = transaction_df['fechaf'].min()
    
    print(f"[DEBUG] Date range in data: {first_date} to {global_last}")
    
    if pd.isna(global_last) or pd.isna(first_date):
        print("[WARNING] No valid dates in transaction data (global_last or first_date is NaT)")
        return pd.DataFrame(columns=['month', 'churned_users', 'total_users', 'churn_rate_pct'])
    
    # Create monthly date range from first to last transaction
    first_date = transaction_df['fechaf'].min()
    months_range = pd.date_range(start=first_date, end=global_last, freq='M')
    
    if len(months_range) == 0:
        print("[WARNING] No months found in date range")
        return pd.DataFrame(columns=['month', 'churned_users', 'total_users', 'churn_rate_pct'])
    
    churn_per_month = []
    month_labels = []
    
    for month_end in months_range:
        # For each user, get their last transaction up to this month
        df_until_month = transaction_df[transaction_df['fechaf'] <= month_end]
        
        if len(df_until_month) == 0:
            continue
        
        # Get last transaction date for each user
        user_last_transactions = df_until_month.groupby('id_user')['fechaf'].max()
        
        # Calculate days since last transaction from the month end
        days_inactive = (month_end - user_last_transactions).dt.days
        
        # Count users with > 42 days of inactivity (churned)
        churned_users = (days_inactive > 42).sum()
        total_users = len(user_last_transactions)
        
        # Calculate churn rate as percentage
        churn_rate_pct = (churned_users / total_users * 100) if total_users > 0 else 0
        
        churn_per_month.append({
            'month': month_end,
            'churned_users': int(churned_users),
            'total_users': int(total_users),
            'churn_rate_pct': churn_rate_pct
        })
        month_labels.append(month_end.strftime('%Y-%m'))
    
    if len(churn_per_month) == 0:
        print("[WARNING] No churn data calculated")
        return pd.DataFrame(columns=['month', 'churned_users', 'total_users', 'churn_rate_pct'])
    
    monthly_churn = pd.DataFrame(churn_per_month)
    
    # Calculate month-to-month change
    monthly_churn['change'] = monthly_churn['churn_rate_pct'].diff()
    monthly_churn['change_pct'] = monthly_churn['churn_rate_pct'].pct_change() * 100
    
    print(f"[OK] Calculated monthly churn for {len(monthly_churn)} months")
    
    return monthly_churn


def calculate_current_churn_status(
    user_df: pd.DataFrame,
    transaction_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Calculate current churn status for users based on 42-day inactivity threshold.
    
    Uses days_last_to_global_last if available, otherwise calculates from transaction data.
    
    Args:
        user_df: User DataFrame with id_user (and optionally days_last_to_global_last)
        transaction_df: Optional transaction DataFrame for calculation if days_last_to_global_last not available
        
    Returns:
        pd.DataFrame: DataFrame with id_user, churn_status (True/False), churn (0/1)
    """
    print("[DASHBOARD] Calculating current churn status...")
    
    result_df = user_df[['id_user']].copy() if 'id_user' in user_df.columns else pd.DataFrame()
    
    if 'days_last_to_global_last' in user_df.columns:
        # Use existing column
        result_df['churn'] = (user_df['days_last_to_global_last'] > 42).astype(int)
        result_df['churn_status'] = result_df['churn'].astype(bool)
        print("[OK] Used days_last_to_global_last column for churn calculation")
        
    elif transaction_df is not None:
        # Calculate from transaction data
        if 'fechaf' not in transaction_df.columns or 'id_user' not in transaction_df.columns:
            raise ValueError("Transaction data must have 'fechaf' and 'id_user' columns")
        
        transaction_df = transaction_df.copy()
        
        # Ensure fechaf is datetime (may already be converted, but ensure it)
        if transaction_df['fechaf'].dtype != 'datetime64[ns]':
            transaction_df['fechaf'] = pd.to_datetime(transaction_df['fechaf'], errors='coerce')
        
        # Validate dates
        valid_dates = transaction_df['fechaf'].notna()
        if valid_dates.sum() == 0:
            print("[WARNING] No valid dates in transaction data, setting all to not churned")
            result_df['churn'] = 0
            result_df['churn_status'] = False
            return result_df
        
        # Get global last transaction date
        global_last = transaction_df['fechaf'].max()
        
        if pd.isna(global_last):
            print("[WARNING] No valid dates in transaction data (global_last is NaT), setting all to not churned")
            result_df['churn'] = 0
            result_df['churn_status'] = False
            return result_df
        
        # Get last transaction per user
        user_last_transactions = transaction_df.groupby('id_user')['fechaf'].max()
        
        # Calculate days inactive
        days_inactive = (global_last - user_last_transactions).dt.days
        
        # Create churn status
        churn_status = (days_inactive > 42)
        
        # Merge with user_df
        churn_df = pd.DataFrame({
            'id_user': user_last_transactions.index,
            'churn': churn_status.astype(int),
            'churn_status': churn_status
        })
        
        # Merge with all users (users without transactions are not churned)
        if 'id_user' in user_df.columns:
            result_df = user_df[['id_user']].merge(churn_df, on='id_user', how='left')
            result_df['churn'] = result_df['churn'].fillna(0).astype(int)
            result_df['churn_status'] = result_df['churn'].astype(bool)
        else:
            result_df = churn_df
        
        print("[OK] Calculated churn status from transaction data")
        
    else:
        # No data available, set all to not churned
        print("[WARNING] No churn data available, setting all users to not churned")
        result_df['churn'] = 0
        result_df['churn_status'] = False
    
    return result_df


def get_risk_distribution(
    user_df: pd.DataFrame,
    prediction_col: str = 'churn_prediction',
    probability_col: str = 'churn_probability'
) -> pd.DataFrame:
    """
    Calculate risk distribution for dashboard visualizations.
    
    Args:
        user_df: User DataFrame with predictions
        prediction_col: Name of prediction column
        probability_col: Name of probability column
        
    Returns:
        pd.DataFrame: Risk distribution by segments
    """
    print("[DASHBOARD] Calculating risk distribution...")
    
    if prediction_col not in user_df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found")
    
    # Add risk tier based on probability
    if probability_col in user_df.columns:
        user_df['risk_tier'] = pd.cut(
            user_df[probability_col],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )
    
    # Calculate distribution
    risk_dist = user_df.groupby('risk_tier').size().reset_index(name='count')
    risk_dist['percentage'] = risk_dist['count'] / risk_dist['count'].sum() * 100
    
    print(f"[OK] Risk distribution calculated")
    
    return risk_dist


# ============================================================================
# SECTION 9: SERIALIZATION HELPERS
# ============================================================================

def save_transformer(
    transformer: PowerTransformer,
    file_path: Union[str, Path]
) -> None:
    """
    Save fitted PowerTransformer to disk.
    
    Args:
        transformer: Fitted transformer
        file_path: Path to save file (.pkl)
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, 'wb') as f:
        pickle.dump(transformer, f)
    
    print(f"[OK] Transformer saved to: {file_path}")


def load_transformer(file_path: Union[str, Path]) -> PowerTransformer:
    """
    Load fitted PowerTransformer from disk.
    
    Args:
        file_path: Path to transformer file (.pkl)
        
    Returns:
        PowerTransformer: Loaded transformer
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Transformer file not found: {file_path}")
    
    with open(file_path, 'rb') as f:
        transformer = pickle.load(f)
    
    print(f"[OK] Transformer loaded from: {file_path}")
    
    return transformer


def cache_processed_data(
    df: pd.DataFrame,
    cache_path: Union[str, Path]
) -> None:
    """
    Cache processed data to Parquet for faster loading.
    
    Args:
        df: Processed DataFrame
        cache_path: Path to cache file (.parquet)
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(cache_path, index=False, compression='snappy')
    
    print(f"[OK] Processed data cached to: {cache_path}")


def load_cached_data(cache_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load cached processed data.
    
    Args:
        cache_path: Path to cache file (.parquet)
        
    Returns:
        pd.DataFrame: Cached data
    """
    cache_path = Path(cache_path)
    
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    
    df = pd.read_parquet(cache_path)
    
    print(f"[OK] Loaded cached data from: {cache_path} ({len(df):,} rows)")
    
    return df


# ============================================================================
# SECTION 10: CONVENIENCE FUNCTIONS
# ============================================================================

def quick_load_and_prepare(
    user_data_path: Union[str, Path],
    transformer_path: Union[str, Path],
    expected_features: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Convenience function: Load data and prepare for inference in one call.
    
    Args:
        user_data_path: Path to user data file
        transformer_path: Path to saved transformer
        expected_features: Optional list of features the model expects
        
    Returns:
        Tuple of (raw_df, prepared_X, user_ids)
    """
    # Load raw data
    df = load_user_data(user_data_path)
    
    # Load transformer
    transformer = load_transformer(transformer_path)
    
    # Prepare for inference with feature alignment
    X = prepare_for_inference(df, transformer, expected_features=expected_features)
    
    # Extract user IDs for mapping predictions back
    user_ids = df['id_user'] if 'id_user' in df.columns else df.index
    
    return df, X, user_ids


# ============================================================================
# MAIN (FOR TESTING)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("DATA LOADER MODULE - TEST")
    print("="*70 + "\n")
    
    # Test loading user data
    try:
        user_data_path = Path(__file__).parent.parent / "ReferenceFiles" / "pase_integrada (3).csv"
        if user_data_path.exists():
            print("Testing user data loading...")
            df = load_user_data(user_data_path)
            print(f"[OK] Loaded {len(df):,} users\n")
            
            # Test feature selection
            print("Testing feature selection...")
            X = select_features(df)
            print(f"[OK] Selected features: {X.shape}\n")
            
            # Test encoding
            print("Testing categorical encoding...")
            X_encoded = encode_categorical_features(X)
            print(f"[OK] Encoded shape: {X_encoded.shape}\n")
            
            print("="*70)
            print("[OK] ALL TESTS PASSED")
            print("="*70)
        else:
            print("[WARNING] Test data not found at expected location")
    except Exception as e:
        print(f"[ERROR] Test failed: {str(e)}")

