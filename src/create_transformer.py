"""
Script to create and save the PowerTransformer used during model training.

This transformer must match the one used when training the models.
Run this once to generate the transformer file for inference.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import (
    load_user_data,
    prepare_training_data,
    save_transformer
)

def main():
    print("="*70)
    print("CREATING POWERTRANSFORMER FROM TRAINING DATA")
    print("="*70 + "\n")
    
    # Load user data
    user_data_path = Path(__file__).parent.parent / "ReferenceFiles" / "pase_integrada (3).csv"
    
    if not user_data_path.exists():
        print(f"[ERROR] User data file not found: {user_data_path}")
        return
    
    print(f"Loading data from: {user_data_path}")
    df = load_user_data(user_data_path)
    
    # Prepare training data (this will fit the transformer)
    print("\nPreparing training data and fitting transformer...")
    X, y, transformer, feature_names = prepare_training_data(df)
    
    # Save transformer
    transformer_path = Path(__file__).parent.parent / "modelos_entrenados" / "power_transformer.pkl"
    print(f"\nSaving transformer to: {transformer_path}")
    save_transformer(transformer, transformer_path)
    
    # Save feature names for reference
    feature_names_path = transformer_path.parent / "feature_names.txt"
    with open(feature_names_path, 'w') as f:
        f.write('\n'.join(feature_names))
    print(f"[OK] Feature names saved to: {feature_names_path}")
    
    print("\n" + "="*70)
    print("[OK] TRANSFORMER CREATION COMPLETE")
    print("="*70)
    print(f"\nTransformer file: {transformer_path}")
    print(f"Feature count: {len(feature_names)}")
    print(f"Training samples: {len(X):,}")
    print(f"Churn rate: {y.mean():.2%}")

if __name__ == "__main__":
    main()


