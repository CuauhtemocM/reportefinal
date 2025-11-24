"""
Inference Module for Churn Risk Dashboard

This module handles:
- Loading trained models (XGBoost and Neural Network)
- Running predictions on user data
- Returning predictions with probabilities

Author: Churn Risk Dashboard Team
"""

import pickle
from pathlib import Path
from typing import Literal, Tuple, Optional
import pandas as pd

from src.data_loader import quick_load_and_prepare

# ============================================================================
# CONSTANTS
# ============================================================================

MODELS_DIR = Path(__file__).parent.parent / "modelos_entrenados"
DEFAULT_TRANSFORMER_PATH = MODELS_DIR / "power_transformer.pkl"
XGBOOST_MODEL_PATH = MODELS_DIR / "xgboost_model.pkl"
NEURAL_NETWORK_MODEL_PATH = MODELS_DIR / "neural_network_model.pkl"


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_models() -> Tuple:
    """
    Load both trained models from pickle files.
    
    Returns:
        Tuple of (xgb_model, nn_model)
        
    Raises:
        FileNotFoundError: If model files are missing
    """
    # Load XGBoost model
    if not XGBOOST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"XGBoost model not found at: {XGBOOST_MODEL_PATH}\n"
            f"Please ensure the model file exists."
        )
    
    with open(XGBOOST_MODEL_PATH, 'rb') as f:
        xgb_model = pickle.load(f)
    
    print(f"[OK] XGBoost model loaded from: {XGBOOST_MODEL_PATH}")
    
    # Load Neural Network model
    if not NEURAL_NETWORK_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Neural Network model not found at: {NEURAL_NETWORK_MODEL_PATH}\n"
            f"Please ensure the model file exists."
        )
    
    with open(NEURAL_NETWORK_MODEL_PATH, 'rb') as f:
        nn_model = pickle.load(f)
    
    print(f"[OK] Neural Network model loaded from: {NEURAL_NETWORK_MODEL_PATH}")
    
    return xgb_model, nn_model


# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_churn(
    user_data_path: str | Path,
    transformer_path: Optional[str | Path] = None,
    model_type: Literal["both", "xgboost", "neural_network"] = "both"
) -> pd.DataFrame:
    """
    Main prediction function: Load data, prepare features, and run predictions.
    
    Args:
        user_data_path: Path to user data file (CSV or Parquet)
        transformer_path: Path to power_transformer.pkl (default: modelos_entrenados/power_transformer.pkl)
        model_type: Which model(s) to use - "both", "xgboost", or "neural_network"
        
    Returns:
        DataFrame with original user data plus prediction columns:
        - id_user: User identifier
        - xgb_prediction: XGBoost prediction (True/False) - if XGBoost used
        - xgb_probability: XGBoost churn probability (0-1) - if XGBoost used
        - nn_prediction: Neural Network prediction (True/False) - if Neural Network used
        - nn_probability: Neural Network churn probability (0-1) - if Neural Network used
        
    Raises:
        FileNotFoundError: If transformer or model files are missing
        ValueError: If model_type is invalid
    """
    # Validate model_type
    if model_type not in ["both", "xgboost", "neural_network"]:
        raise ValueError(
            f"Invalid model_type: {model_type}\n"
            f"Must be one of: 'both', 'xgboost', 'neural_network'"
        )
    
    # Set default transformer path if not provided
    if transformer_path is None:
        transformer_path = DEFAULT_TRANSFORMER_PATH
    
    # Check transformer exists
    transformer_path = Path(transformer_path)
    if not transformer_path.exists():
        raise FileNotFoundError(
            f"Transformer not found at: {transformer_path}\n"
            f"Please ensure the transformer file exists."
        )
    
    print("\n" + "="*70)
    print("RUNNING CHURN PREDICTIONS")
    print("="*70)
    print(f"User data: {user_data_path}")
    print(f"Transformer: {transformer_path}")
    print(f"Model type: {model_type}\n")
    
    # Load models first to get expected features
    xgb_model, nn_model = load_models()
    
    # Get expected features from XGBoost model (both models should have same features)
    expected_features = None
    if hasattr(xgb_model, 'feature_names_in_'):
        expected_features = xgb_model.feature_names_in_.tolist()
        print(f"[INFO] Model expects {len(expected_features)} features")
    
    # Load and prepare data using data_loader with feature alignment
    raw_df, X, user_ids = quick_load_and_prepare(
        user_data_path=user_data_path,
        transformer_path=transformer_path,
        expected_features=expected_features
    )
    
    # Create results DataFrame starting with raw data
    results_df = raw_df.copy()
    
    # Run predictions based on model_type
    if model_type in ["both", "xgboost"]:
        print("\n[PROCESSING] Running XGBoost predictions...")
        xgb_predictions = xgb_model.predict(X)
        xgb_probabilities = xgb_model.predict_proba(X)[:, 1]
        
        results_df['xgb_prediction'] = xgb_predictions
        results_df['xgb_probability'] = xgb_probabilities
        
        print(f"[OK] XGBoost predictions complete: {len(xgb_predictions):,} users")
        print(f"     Churn rate: {xgb_predictions.mean():.2%}")
    
    if model_type in ["both", "neural_network"]:
        print("\n[PROCESSING] Running Neural Network predictions...")
        nn_predictions = nn_model.predict(X)
        nn_probabilities = nn_model.predict_proba(X)[:, 1]
        
        results_df['nn_prediction'] = nn_predictions
        results_df['nn_probability'] = nn_probabilities
        
        print(f"[OK] Neural Network predictions complete: {len(nn_predictions):,} users")
        print(f"     Churn rate: {nn_predictions.mean():.2%}")
    
    print("\n" + "="*70)
    print(f"[OK] PREDICTIONS COMPLETE: {len(results_df):,} users")
    print("="*70 + "\n")
    
    return results_df


# ============================================================================
# MAIN (FOR TESTING)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("INFERENCE MODULE - TEST")
    print("="*70 + "\n")
    
    try:
        # Test with default data
        user_data_path = Path(__file__).parent.parent / "ReferenceFiles" / "pase_integrada (3).csv"
        
        if user_data_path.exists():
            print("Testing predictions with sample data...")
            
            # Test with both models (small sample for speed)
            # Note: This will process all users, which may take time
            # For quick test, you could slice the data first
            
            results = predict_churn(
                user_data_path=user_data_path,
                model_type="both"
            )
            
            print(f"\n[OK] Test complete!")
            print(f"Results shape: {results.shape}")
            print(f"Columns: {results.columns.tolist()}")
            print(f"\nSample predictions:")
            print(results[['id_user', 'xgb_prediction', 'xgb_probability', 
                          'nn_prediction', 'nn_probability']].head(10))
            
        else:
            print(f"[WARNING] Test data not found at: {user_data_path}")
            print("Skipping prediction test.")
            
    except Exception as e:
        print(f"[ERROR] Test failed: {str(e)}")

