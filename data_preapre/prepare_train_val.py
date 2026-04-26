"""
Split extracted features into train/validation sets for model training.
Also handles creating dummy speech embeddings if needed.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import argparse


def split_features(features_csv, train_output, val_output, test_size=0.2, random_state=42):
    """
    Split features CSV into train and validation sets.
    
    Args:
        features_csv: Path to input features CSV
        train_output: Path to save training features
        val_output: Path to save validation features
        test_size: Proportion of data for validation (default 0.2)
        random_state: Random seed for reproducibility
    """
    # Load features
    df = pd.read_csv(features_csv)
    
    print(f"Total samples: {len(df)}")
    print(f"CN samples: {sum(df['label']=='cn')}")
    print(f"AD samples: {sum(df['label']=='ad')}")
    
    # Split stratified by label
    train_df, val_df = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state,
        stratify=df['label']
    )
    
    print(f"\nTrain set: {len(train_df)} samples (CN: {sum(train_df['label']=='cn')}, AD: {sum(train_df['label']=='ad')})")
    print(f"Val set: {len(val_df)} samples (CN: {sum(val_df['label']=='cn')}, AD: {sum(val_df['label']=='ad')})")
    
    # Save splits
    train_df.to_csv(train_output, index=False)
    val_df.to_csv(val_output, index=False)
    
    print(f"\nSaved train features to: {train_output}")
    print(f"Saved val features to: {val_output}")
    
    return train_df, val_df


def create_dummy_speech_embeddings(features_csv, output_prefix, embedding_dim=768):
    """
    Create dummy speech embeddings for testing (random vectors).
    In production, replace with actual speech embeddings from audio.
    
    Args:
        features_csv: Path to features CSV (to get number of samples)
        output_prefix: Prefix for output files ('train' or 'val')
        embedding_dim: Dimension of speech embeddings (e.g., 768 for Wav2Vec2)
    """
    df = pd.read_csv(features_csv)
    n_samples = len(df)
    
    # Create random embeddings (replace with actual speech embeddings)
    embeddings = np.random.randn(n_samples, embedding_dim).astype(np.float32)
    
    # Normalize embeddings
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    
    output_file = f"{output_prefix}_speech_emb.npy"
    np.save(output_file, embeddings)
    
    print(f"Created dummy speech embeddings: {output_file} (shape: {embeddings.shape})")
    print("⚠️  Note: Replace with actual speech embeddings from audio in production!")
    
    return embeddings


def main():
    parser = argparse.ArgumentParser(description='Prepare train/val splits for AD classification')
    parser.add_argument('--input', type=str, required=True,
                       help='Input features CSV file')
    parser.add_argument('--train_features', type=str, default='train_features.csv',
                       help='Output training features CSV')
    parser.add_argument('--val_features', type=str, default='val_features.csv',
                       help='Output validation features CSV')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Validation set proportion (default: 0.2)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--create_dummy_embeddings', action='store_true',
                       help='Create dummy speech embeddings for testing')
    parser.add_argument('--embedding_dim', type=int, default=768,
                       help='Speech embedding dimension (default: 768)')
    
    args = parser.parse_args()
    
    # Split features
    train_df, val_df = split_features(
        args.input,
        args.train_features,
        args.val_features,
        args.test_size,
        args.random_seed
    )
    
    # Optionally create dummy speech embeddings
    if args.create_dummy_embeddings:
        print("\n=== Creating Dummy Speech Embeddings ===")
        create_dummy_speech_embeddings(args.train_features, 'train', args.embedding_dim)
        create_dummy_speech_embeddings(args.val_features, 'val', args.embedding_dim)
        print("\n✓ All files ready for training!")
        print("\nTo train the model, run:")
        print("  cd /root/dementia_detection/alzh_detector_pitt")
        print("  python train.py")


if __name__ == '__main__':
    main()


