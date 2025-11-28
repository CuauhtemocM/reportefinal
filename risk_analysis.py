"""
Risk Level Analysis Script

Answers 6 analytical questions about Low/Medium/High risk users:
1. Mode age per risk level
2. Predominant gender per risk level
3. Mode transaction amount per risk level
4. Mode transaction count per risk level
5. Top 3 occupations per risk level
6. Predominant user channel per risk level

Usage: python risk_analysis.py
"""

import pandas as pd
from pathlib import Path
from src.inference import predict_churn

# ============================================================================
# CONFIGURATION
# ============================================================================

USER_FILE = "ReferenceFiles/pase_integrada (3).csv"

# Risk level bins based on xgb_probability
RISK_BINS = [0, 0.3, 0.6, 1.0]
RISK_LABELS = ['Low Risk', 'Medium Risk', 'High Risk']


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data_with_predictions():
    """Load user data and run ML predictions to get risk probabilities."""
    print("=" * 60)
    print("LOADING DATA AND RUNNING PREDICTIONS")
    print("=" * 60)
    
    # Run inference to get predictions
    print(f"\nLoading data from: {USER_FILE}")
    df = predict_churn(USER_FILE, model_type="xgboost")
    
    print(f"Loaded {len(df):,} users")
    print(f"Columns with predictions: {[c for c in df.columns if 'xgb' in c or 'probability' in c]}")
    
    return df


def categorize_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Add risk_level column based on xgb_probability."""
    prob_col = 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
    
    if prob_col not in df.columns:
        raise ValueError(f"Probability column not found. Available: {df.columns.tolist()}")
    
    df['risk_level'] = pd.cut(
        df[prob_col],
        bins=RISK_BINS,
        labels=RISK_LABELS,
        include_lowest=True
    )
    
    # Print distribution
    print("\nRisk Level Distribution:")
    print(df['risk_level'].value_counts().sort_index())
    
    return df


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_age_segments(df: pd.DataFrame) -> dict:
    """Q1: What is the age distribution for each risk level?"""
    if 'age' not in df.columns:
        return {"error": "Age column not found"}
    
    # Define meaningful age segments
    age_bins = [0, 25, 35, 45, 55, 65, 200]
    age_labels = ['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    
    df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels, include_lowest=True)
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            age_dist = level_df['age_group'].value_counts(normalize=True).head(3)
            segments = [f"{grp}: {pct*100:.1f}%" for grp, pct in age_dist.items()]
            result[level] = segments
    return result


def analyze_predominant_gender(df: pd.DataFrame) -> dict:
    """Q2: What is the predominant gender for each risk level?"""
    if 'gender' not in df.columns:
        return {"error": "Gender column not found"}
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            gender_counts = level_df['gender'].value_counts()
            predominant = gender_counts.idxmax()
            pct = (gender_counts.max() / len(level_df) * 100)
            result[level] = f"{predominant} ({pct:.1f}%)"
    return result


def analyze_mode_transaction_amount(df: pd.DataFrame) -> dict:
    """Q3: What is the mode transaction amount and range for each risk level?"""
    if 'total_amount' not in df.columns:
        return {"error": "total_amount column not found"}
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            mode_amt = level_df['total_amount'].mode()
            min_amt = level_df['total_amount'].min()
            max_amt = level_df['total_amount'].max()
            mode_val = f"${mode_amt.iloc[0]:,.2f}" if len(mode_amt) > 0 else "N/A"
            result[level] = f"Mode: {mode_val}, Range: ${min_amt:,.0f}-${max_amt:,.0f}"
    return result


def analyze_mode_transaction_count(df: pd.DataFrame) -> dict:
    """Q4: What is the mode transaction count and range for each risk level?"""
    if 'total_trx' not in df.columns:
        return {"error": "total_trx column not found"}
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            mode_trx = level_df['total_trx'].mode()
            min_trx = int(level_df['total_trx'].min())
            max_trx = int(level_df['total_trx'].max())
            mode_val = int(mode_trx.iloc[0]) if len(mode_trx) > 0 else "N/A"
            result[level] = f"Mode: {mode_val}, Range: {min_trx}-{max_trx}"
    return result


def analyze_top_occupations(df: pd.DataFrame, top_n: int = 3) -> dict:
    """Q5: What are the top 3 occupations for each risk level?"""
    if 'occupation' not in df.columns:
        return {"error": "Occupation column not found"}
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            top_occs = level_df['occupation'].value_counts().head(top_n)
            total = len(level_df)
            result[level] = [
                f"{occ} ({count:,} users, {count/total*100:.1f}%)" 
                for occ, count in top_occs.items()
            ]
    return result


def analyze_predominant_userchannel(df: pd.DataFrame) -> dict:
    """Q6: What is the predominant user channel for each risk level?"""
    if 'userchannel' not in df.columns:
        return {"error": "userchannel column not found"}
    
    result = {}
    for level in RISK_LABELS:
        level_df = df[df['risk_level'] == level]
        if len(level_df) > 0:
            channel_counts = level_df['userchannel'].value_counts()
            predominant = channel_counts.idxmax()
            pct = (channel_counts.max() / len(level_df) * 100)
            result[level] = f"{predominant} ({pct:.1f}%)"
    return result


# ============================================================================
# MAIN OUTPUT
# ============================================================================

def print_results(title: str, results: dict):
    """Print formatted results."""
    print(f"\n{'-' * 50}")
    print(f"  {title}")
    print(f"{'-' * 50}")
    
    for level in RISK_LABELS:
        if level in results:
            value = results[level]
            if isinstance(value, list):
                print(f"\n  {level}:")
                for i, item in enumerate(value, 1):
                    print(f"    {i}. {item}")
            else:
                print(f"  {level}: {value}")


def main():
    """Run all analyses and print results."""
    print("\n" + "=" * 60)
    print("  RISK LEVEL ANALYSIS")
    print("=" * 60)
    
    # Load data with predictions
    df = load_data_with_predictions()
    
    # Categorize risk levels
    df = categorize_risk(df)
    
    # Run all analyses
    print("\n" + "=" * 60)
    print("  ANALYSIS RESULTS")
    print("=" * 60)
    
    # Q1: Age Distribution
    print_results("Q1: AGE DISTRIBUTION BY RISK LEVEL", analyze_age_segments(df))
    
    # Q2: Predominant Gender
    print_results("Q2: PREDOMINANT GENDER BY RISK LEVEL", analyze_predominant_gender(df))
    
    # Q3: Mode Transaction Amount
    print_results("Q3: MODE TRANSACTION AMOUNT BY RISK LEVEL", analyze_mode_transaction_amount(df))
    
    # Q4: Mode Transaction Count
    print_results("Q4: MODE TRANSACTION COUNT BY RISK LEVEL", analyze_mode_transaction_count(df))
    
    # Q5: Top 3 Occupations
    print_results("Q5: TOP 3 OCCUPATIONS BY RISK LEVEL", analyze_top_occupations(df))
    
    # Q6: Predominant User Channel
    print_results("Q6: PREDOMINANT USER CHANNEL BY RISK LEVEL", analyze_predominant_userchannel(df))
    
    print("\n" + "=" * 60)
    print("  ANALYSIS COMPLETE")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

