# Data Loader Module Documentation

## Overview

The `data_loader.py` module provides a complete data pipeline for the Churn Risk Dashboard. It handles:
- Loading and validating data files (CSV/Parquet)
- Feature engineering and selection
- Data cleaning and preprocessing
- Feature transformation (matching training pipeline)
- Dashboard metrics aggregation
- Transformer serialization

## Quick Start

### 1. Load Data for Inference (Dashboard)

```python
from src.data_loader import quick_load_and_prepare

# Load and prepare data in one call
raw_df, X, user_ids = quick_load_and_prepare(
    user_data_path="ReferenceFiles/pase_integrada (3).csv",
    transformer_path="modelos_entrenados/power_transformer.pkl"
)

# X is now ready for model.predict()
# raw_df contains original user data
# user_ids for mapping predictions back to users
```

### 2. Load Data Step-by-Step

```python
from src.data_loader import (
    load_user_data,
    load_transformer,
    prepare_for_inference
)

# Step 1: Load raw data
df = load_user_data("ReferenceFiles/pase_integrada (3).csv")

# Step 2: Load transformer
transformer = load_transformer("modelos_entrenados/power_transformer.pkl")

# Step 3: Prepare for inference
X = prepare_for_inference(df, transformer)

# Now use X for predictions
```

### 3. Load Transaction Data for Dashboard

```python
from src.data_loader import (
    load_transaction_data,
    aggregate_monthly_metrics
)

# Load transaction history
transactions = load_transaction_data("ReferenceFiles/combined_transactions (1).csv")

# Aggregate by month for time-series plots
monthly_metrics = aggregate_monthly_metrics(transactions)
# Returns: DataFrame with columns: month, unique_users, total_transactions, total_amount
```

### 4. Calculate Dashboard Statistics

```python
from src.data_loader import calculate_churn_stats, get_risk_distribution

# Calculate churn statistics
stats = calculate_churn_stats(user_df)
# Returns dict with: overall_churn_rate, churn_by_tier, churn_by_gender, etc.

# Calculate risk distribution (after predictions)
user_df['churn_prediction'] = model.predict(X)
user_df['churn_probability'] = model.predict_proba(X)[:, 1]

risk_dist = get_risk_distribution(
    user_df,
    prediction_col='churn_prediction',
    probability_col='churn_probability'
)
# Returns: DataFrame with risk tiers and counts
```

## Key Features

### Selected Features (Matching Training)

**Numerical Variables (4):**
- `total_amount`: Total transaction amount per user
- `total_trx`: Total number of transactions
- `llamadas_cc`: Number of contact center calls
- `aht_promedio_cc`: Average handling time in contact center

**Categorical Variables (6):**
- `share_tier`: User tier based on transaction share
- `antiguedad_categoria`: Client seniority category
- `usertype`: Type of user
- `gender`: User gender
- `occupation`: User occupation
- `creationflow`: Account creation flow

### Transformation Pipeline

The module applies the exact same transformations used during training:

1. **Feature Selection**: Extract NUM_VARS + CAT_VARS
2. **Missing Value Handling**: 
   - Numerical: Fill with 0 or median
   - Categorical: Fill with 'Unknown'
3. **One-Hot Encoding**: Categorical variables (drop_first=True)
4. **Power Transform**: Yeo-Johnson transformation with standardization on numerical features

## Important Notes

### Inference vs Training

**For Inference (Dashboard):**
- No data filtering applied
- All users are processed, even new ones
- Missing values are filled intelligently
- Uses pre-fitted transformer

**For Training (Model Development):**
- Filters users with `antiguedad_cliente_days >= 60`
- Drops rows with missing target values
- Fits new transformer on training data

### File Formats

The module supports:
- **CSV**: Automatically detects encoding (utf-8, latin-1, iso-8859-1, cp1252)
- **Parquet**: For efficient storage and faster loading

### Required Data Structure

**User Data (`pase_integrada (3).csv`):**
Must contain the 10 feature columns plus `id_user`. Optional columns like `churn`, `last_transaction_date`, etc. are preserved but not required for inference.

**Transaction Data (`combined_transactions (1).csv`):**
Must contain: `fechaf`, `evento2`, `trnx`, `amount`, `id_user`

## Functions Reference

### Core Loading
- `load_file_smart()`: Auto-detect and load CSV/Parquet
- `load_user_data()`: Load user data with validation
- `load_transaction_data()`: Load transaction history

### Validation
- `validate_schema()`: Check required columns
- `validate_user_data()`: Validate data ranges and types

### Preprocessing
- `handle_missing_values()`: Fill or drop missing values
- `select_features()`: Extract modeling features
- `encode_categorical_features()`: One-hot encoding
- `transform_numerical_features()`: Apply PowerTransformer

### Pipelines
- `prepare_for_inference()`: Complete pipeline for prediction
- `prepare_training_data()`: Complete pipeline for training
- `quick_load_and_prepare()`: Convenience wrapper

### Dashboard Utilities
- `aggregate_monthly_metrics()`: Time-series aggregation
- `calculate_churn_stats()`: KPI calculations
- `get_risk_distribution()`: Risk tier distribution

### Serialization
- `save_transformer()`: Save fitted transformer
- `load_transformer()`: Load transformer
- `cache_processed_data()`: Cache to Parquet
- `load_cached_data()`: Load cached data

## Example: Complete Inference Flow

```python
from src.data_loader import *
import pickle

# 1. Load models
with open('modelos_entrenados/xgboost_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

with open('modelos_entrenados/neural_network_model.pkl', 'rb') as f:
    nn_model = pickle.load(f)

# 2. Load and prepare data
raw_df, X, user_ids = quick_load_and_prepare(
    user_data_path="ReferenceFiles/pase_integrada (3).csv",
    transformer_path="modelos_entrenados/power_transformer.pkl"
)

# 3. Make predictions
xgb_pred = xgb_model.predict(X)
xgb_proba = xgb_model.predict_proba(X)[:, 1]

nn_pred = nn_model.predict(X)
nn_proba = nn_model.predict_proba(X)[:, 1]

# 4. Add predictions to raw data
raw_df['xgb_prediction'] = xgb_pred
raw_df['xgb_probability'] = xgb_proba
raw_df['nn_prediction'] = nn_pred
raw_df['nn_probability'] = nn_proba

# 5. Calculate statistics for dashboard
stats = calculate_churn_stats(raw_df)
risk_dist = get_risk_distribution(raw_df, 
                                   prediction_col='xgb_prediction',
                                   probability_col='xgb_probability')

print(f"Overall churn rate: {stats['overall_churn_rate']:.2%}")
print(f"\nRisk distribution:\n{risk_dist}")
```

## Testing

Run the module directly to test basic functionality:

```bash
python src/data_loader.py
```

This will:
1. Load the reference user data
2. Test feature selection
3. Test categorical encoding
4. Display results

## Generated Files

After running `create_transformer.py`, you'll have:
- `modelos_entrenados/power_transformer.pkl`: Fitted transformer
- `modelos_entrenados/feature_names.txt`: List of feature names after encoding

These files must exist before running the dashboard.


