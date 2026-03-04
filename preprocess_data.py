"""
Data Preprocessing Script for GNN Anomaly Detection

This script preprocesses raw datasets and creates standardized formats
for both Twitter bot detection and Elliptic Bitcoin fraud detection.

Usage:
    python preprocess_data.py --dataset twitter
    python preprocess_data.py --dataset elliptic
    python preprocess_data.py --all
"""

import argparse
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path
import pickle
import networkx as nx
from typing import Dict, List, Tuple, Optional
import json


def preprocess_twitter_data(raw_path: str = "data/raw/twitter", 
                           output_path: str = "data/processed") -> Dict:
    """
    Preprocess Twitter bot detection dataset.
    
    Args:
        raw_path: Path to raw Twitter data
        output_path: Path to save processed data
        
    Returns:
        Dictionary with processed data statistics
        
    Raises:
        FileNotFoundError: If Twitter dataset files are not found
    """
    print("=== Preprocessing Twitter Data ===")
    
    raw_dir = Path(raw_path)
    processed_dir = Path(output_path)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Load raw data
    try:
        nodes_file = raw_dir / "twitter_nodes.csv"
        edges_file = raw_dir / "twitter_edges.csv"
        
        if not nodes_file.exists() or not edges_file.exists():
            print("❌ Twitter dataset files not found!")
            print(f"Expected: {nodes_file}")
            print(f"Expected: {edges_file}")
            print("Please download Twitter dataset first using download_real_data.py")
            raise FileNotFoundError("Twitter dataset not found")
        
        nodes_df = pd.read_csv(nodes_file)
        edges_df = pd.read_csv(edges_file)
        
        print(f"✅ Loaded Twitter data: {len(nodes_df)} nodes, {len(edges_df)} edges")
        
    except FileNotFoundError:
        raise FileNotFoundError("Twitter dataset files not found. Please run download_real_data.py first")
    
    # Data cleaning and preprocessing
    processed_nodes_df = preprocess_twitter_nodes(nodes_df)
    processed_edges_df = preprocess_twitter_edges(edges_df, processed_nodes_df)
    
    # Create PyTorch Geometric Data object
    data = create_twitter_pyg_data(processed_nodes_df, processed_edges_df)
    
    # Save processed data
    save_processed_data(data, processed_dir / "twitter_processed.pkl")
    
    # Create data splits
    create_data_splits(data, processed_dir, "twitter")
    
    # Generate statistics
    stats = generate_twitter_statistics(processed_nodes_df, processed_edges_df, data)
    
    # Save statistics
    with open(processed_dir / "twitter_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    
    print(f"✅ Twitter data preprocessing completed. Saved to {processed_dir}")
    return stats


def preprocess_twitter_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess Twitter node features."""
    print("Preprocessing Twitter node features...")
    
    # Handle missing values
    df = df.fillna(0)
    
    # Feature engineering
    if 'followers_count' in df.columns and 'following_count' in df.columns:
        # Create follower/following ratio
        df['follower_ratio'] = df['followers_count'] / (df['following_count'] + 1)
        
        # Create activity metrics
        df['tweets_per_day'] = df['tweet_count'] / 365  # Approximate
        
        # Log transform skewed features
        df['log_followers'] = np.log1p(df['followers_count'])
        df['log_following'] = np.log1p(df['following_count'])
        df['log_tweets'] = np.log1p(df['tweet_count'])
    
    # Normalize numerical features
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    numerical_columns = [col for col in numerical_columns if col not in ['label']]
    
    if numerical_columns:
        scaler = StandardScaler()
        df[numerical_columns] = scaler.fit_transform(df[numerical_columns])
    
    # Ensure labels are binary (0: human, 1: bot)
    if 'label' in df.columns:
        df['label'] = (df['label'] == 1).astype(int)
    
    return df


def preprocess_twitter_edges(df: pd.DataFrame, nodes_df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess Twitter edge relationships."""
    print("Preprocessing Twitter edge relationships...")
    
    # Remove self-loops
    df = df[df['source'] != df['target']]
    
    # Remove duplicate edges (make undirected)
    df = df.copy()
    df['sorted_pair'] = df.apply(lambda x: tuple(sorted([x['source'], x['target']])), axis=1)
    df = df.drop_duplicates('sorted_pair').drop('sorted_pair', axis=1)
    
    # Filter edges to only include existing nodes
    valid_nodes = set(nodes_df.index) if nodes_df.index.name else set(range(len(nodes_df)))
    df = df[(df['source'].isin(valid_nodes)) & (df['target'].isin(valid_nodes))]
    
    return df.reset_index(drop=True)


def create_twitter_pyg_data(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> Data:
    """Create PyTorch Geometric Data object for Twitter."""
    # Extract features
    feature_columns = [col for col in nodes_df.columns 
                       if col not in ['user_id', 'label', 'node_id', 'id']]
    
    x = torch.tensor(nodes_df[feature_columns].values, dtype=torch.float)
    
    # Create edge index
    edge_index = torch.tensor([edges_df['source'].values, edges_df['target'].values], dtype=torch.long)
    
    # Extract labels
    if 'label' in nodes_df.columns:
        y = torch.tensor(nodes_df['label'].values, dtype=torch.long)
    else:
        y = torch.zeros(len(nodes_df), dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=y)


def preprocess_elliptic_data(raw_path: str = "data/raw/elliptic", 
                           output_path: str = "data/processed") -> Dict:
    """
    Preprocess Elliptic Bitcoin transaction dataset.
    
    Args:
        raw_path: Path to raw Elliptic data
        output_path: Path to save processed data
        
    Returns:
        Dictionary with processed data statistics
        
    Raises:
        FileNotFoundError: If Elliptic dataset files are not found
    """
    print("=== Preprocessing Elliptic Data ===")
    
    raw_dir = Path(raw_path)
    processed_dir = Path(output_path)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Load raw data
    try:
        # Try different possible Elliptic file names
        possible_files = [
            ("elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"),
            ("elliptic_nodes.csv", "elliptic_edges.csv", None),
            ("Elliptic.csv", None, None)
        ]
        
        nodes_df = None
        edges_df = None
        classes_df = None
        
        for nodes_file, edges_file, classes_file in possible_files:
            nodes_path = raw_dir / nodes_file
            edges_path = raw_dir / edges_file if edges_file else None
            classes_path = raw_dir / classes_file if classes_file else None
            
            if nodes_path.exists():
                try:
                    nodes_df = pd.read_csv(nodes_path)
                    if edges_path and edges_path.exists():
                        edges_df = pd.read_csv(edges_path)
                    if classes_path and classes_path.exists():
                        classes_df = pd.read_csv(classes_path)
                    break
                except:
                    continue
        
        if nodes_df is None:
            print("❌ Elliptic dataset files not found!")
            print("Expected files:")
            print("  - elliptic_txs_features.csv")
            print("  - elliptic_txs_edgelist.csv") 
            print("  - elliptic_txs_classes.csv")
            print("Please download Elliptic dataset first using download_real_data.py")
            raise FileNotFoundError("Elliptic dataset not found")
        
        print(f"✅ Loaded Elliptic data: {len(nodes_df)} transactions")
        if edges_df is not None:
            print(f"   Edges: {len(edges_df)}")
        if classes_df is not None:
            print(f"   Classes: {len(classes_df)}")
        
    except FileNotFoundError:
        raise FileNotFoundError("Elliptic dataset files not found. Please run download_real_data.py first")
    
    # Merge classes with features if separate
    if classes_df is not None:
        nodes_df = nodes_df.merge(classes_df, on='tx_id', how='left')
    
    # Data preprocessing
    processed_nodes_df = preprocess_elliptic_nodes(nodes_df)
    
    # Handle edges
    if edges_df is not None:
        processed_edges_df = preprocess_elliptic_edges(edges_df, processed_nodes_df)
    else:
        # Create empty edges DataFrame if no edges found
        processed_edges_df = pd.DataFrame(columns=['source_tx', 'target_tx'])
    
    # Create PyTorch Geometric Data object
    data = create_elliptic_pyg_data(processed_nodes_df, processed_edges_df)
    
    # Save processed data
    save_processed_data(data, processed_dir / "elliptic_processed.pkl")
    
    # Create data splits
    create_data_splits(data, processed_dir, "elliptic")
    
    # Generate statistics
    stats = generate_elliptic_statistics(processed_nodes_df, processed_edges_df, data)
    
    # Save statistics
    with open(processed_dir / "elliptic_stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    
    print(f"✅ Elliptic data preprocessing completed. Saved to {processed_dir}")
    return stats


def preprocess_elliptic_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess Elliptic transaction features."""
    print("Preprocessing Elliptic transaction features...")
    
    # Handle missing values
    df = df.fillna(0)
    
    # Filter out unknown labels (label=2) for supervised learning
    if 'label' in df.columns:
        df_known = df[df['label'] != 2].copy()
        print(f"Using {len(df_known)} labeled transactions (excluding unknown)")
    else:
        df_known = df.copy()
    
    # Feature engineering for Bitcoin transactions
    if 'timestamp' in df_known.columns:
        # Create temporal features
        df_known['time_group'] = df_known['timestamp'] // 10  # Group by time periods
        
        # One-hot encode time groups
        time_dummies = pd.get_dummies(df_known['time_group'], prefix='time')
        df_known = pd.concat([df_known, time_dummies], axis=1)
    
    # Normalize transaction features
    feature_columns = [col for col in df_known.columns 
                      if col.startswith('feature_') or col.startswith('time_')]
    
    if feature_columns:
        scaler = StandardScaler()
        df_known[feature_columns] = scaler.fit_transform(df_known[feature_columns])
    
    # Ensure labels are binary (0: legitimate, 1: fraudulent)
    if 'label' in df_known.columns:
        df_known['label'] = (df_known['label'] == 1).astype(int)
    
    return df_known


def preprocess_elliptic_edges(df: pd.DataFrame, nodes_df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess Elliptic transaction relationships."""
    print("Preprocessing Elliptic transaction relationships...")
    
    # Remove self-loops
    df = df[df['source_tx'] != df['target_tx']]
    
    # Filter edges to only include existing transactions
    valid_tx_ids = set(nodes_df.index) if nodes_df.index.name else set(range(len(nodes_df)))
    df = df[(df['source_tx'].isin(valid_tx_ids)) & (df['target_tx'].isin(valid_tx_ids))]
    
    return df.reset_index(drop=True)


def create_elliptic_pyg_data(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> Data:
    """Create PyTorch Geometric Data object for Elliptic."""
    # Extract features
    feature_columns = [col for col in nodes_df.columns 
                       if col not in ['tx_id', 'label', 'node_id', 'id', 'timestamp', 'time_group']]
    
    x = torch.tensor(nodes_df[feature_columns].values, dtype=torch.float)
    
    # Create edge index
    edge_index = torch.tensor([edges_df['source_tx'].values, edges_df['target_tx'].values], dtype=torch.long)
    
    # Extract labels
    if 'label' in nodes_df.columns:
        y = torch.tensor(nodes_df['label'].values, dtype=torch.long)
    else:
        y = torch.zeros(len(nodes_df), dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=y)


def create_synthetic_twitter_data(output_dir: Path) -> Dict:
    """Create synthetic Twitter data for testing."""
    print("Creating synthetic Twitter data...")
    
    n_users = 2000
    n_features = 15
    
    # Generate features
    np.random.seed(42)
    features = np.random.randn(n_users, n_features)
    
    # Twitter-specific features
    followers = np.random.exponential(scale=1000, size=n_users).astype(int)
    following = np.random.exponential(scale=500, size=n_users).astype(int)
    tweets = np.random.exponential(scale=2000, size=n_users).astype(int)
    
    # Labels (20% bots)
    labels = np.random.choice([0, 1], size=n_users, p=[0.8, 0.2])
    
    # Create DataFrame
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    data = np.column_stack([features, followers, following, tweets])
    columns = feature_cols + ['followers_count', 'following_count', 'tweet_count']
    
    df = pd.DataFrame(data, columns=columns)
    df['label'] = labels
    
    # Create edges
    n_edges = 5000
    edges = []
    for _ in range(n_edges):
        source = np.random.randint(0, n_users)
        target = np.random.randint(0, n_users)
        if source != target:
            edges.append([source, target])
    
    edge_df = pd.DataFrame(edges, columns=['source', 'target'])
    
    # Save data
    df.to_csv(output_dir / "twitter_nodes.csv", index=False)
    edge_df.to_csv(output_dir / "twitter_edges.csv", index=False)
    
    return {"nodes": n_users, "edges": n_edges, "bots": labels.sum()}


def create_synthetic_elliptic_data(output_dir: Path) -> Dict:
    """Create synthetic Elliptic data for testing."""
    print("Creating synthetic Elliptic data...")
    
    n_transactions = 3000
    n_features = 50
    
    # Generate features
    np.random.seed(42)
    features = np.random.randn(n_transactions, n_features)
    
    # Labels (10% fraudulent)
    labels = np.random.choice([0, 1], size=n_transactions, p=[0.9, 0.1])
    
    # Timestamps
    timestamps = np.random.randint(1, 50, size=n_transactions)
    
    # Create DataFrame
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    data = np.column_stack([features, timestamps])
    columns = feature_cols + ['timestamp']
    
    df = pd.DataFrame(data, columns=columns)
    df['label'] = labels
    
    # Create edges (transaction flow)
    n_edges = 8000
    edges = []
    for _ in range(n_edges):
        source = np.random.randint(0, n_transactions)
        target = np.random.randint(0, n_transactions)
        if source != target:
            edges.append([source, target])
    
    edge_df = pd.DataFrame(edges, columns=['source_tx', 'target_tx'])
    
    # Save data
    df.to_csv(output_dir / "elliptic_nodes.csv", index=False)
    edge_df.to_csv(output_dir / "elliptic_edges.csv", index=False)
    
    return {"transactions": n_transactions, "edges": n_edges, "fraudulent": labels.sum()}


def save_processed_data(data: Data, filepath: Path):
    """Save processed PyTorch Geometric data."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Processed data saved to {filepath}")


def create_data_splits(data: Data, output_dir: Path, dataset_name: str):
    """Create train/test splits for the dataset."""
    # Get labeled nodes
    labeled_mask = data.y >= 0
    labeled_indices = torch.where(labeled_mask)[0]
    
    if len(labeled_indices) == 0:
        print("No labeled data found for splitting")
        return
    
    # Split into train/test (80/20)
    train_indices, test_indices = train_test_split(
        labeled_indices.numpy(), test_size=0.2, random_state=42, stratify=data.y[labeled_mask].numpy()
    )
    
    # Create masks
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    
    train_mask[train_indices] = True
    test_mask[test_indices] = True
    
    # Save masks
    masks = {
        'train_mask': train_mask,
        'test_mask': test_mask,
        'labeled_mask': labeled_mask
    }
    
    with open(output_dir / f"{dataset_name}_masks.pkl", 'wb') as f:
        pickle.dump(masks, f)
    
    print(f"Data splits created: {len(train_indices)} train, {len(test_indices)} test")


def generate_twitter_statistics(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, data: Data) -> Dict:
    """Generate statistics for Twitter dataset."""
    stats = {
        'dataset': 'twitter',
        'nodes': data.num_nodes,
        'edges': data.num_edges,
        'features': data.num_features,
        'bot_ratio': float(data.y.float().mean()),
        'density': float(data.num_edges / (data.num_nodes * (data.num_nodes - 1))),
        'avg_degree': float(2 * data.num_edges / data.num_nodes),
        'feature_stats': {
            'mean': float(data.x.mean()),
            'std': float(data.x.std())
        }
    }
    return stats


def generate_elliptic_statistics(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, data: Data) -> Dict:
    """Generate statistics for Elliptic dataset."""
    stats = {
        'dataset': 'elliptic',
        'nodes': data.num_nodes,
        'edges': data.num_edges,
        'features': data.num_features,
        'fraud_ratio': float(data.y.float().mean()),
        'density': float(data.num_edges / (data.num_nodes * (data.num_nodes - 1))),
        'avg_degree': float(2 * data.num_edges / data.num_nodes),
        'feature_stats': {
            'mean': float(data.x.mean()),
            'std': float(data.x.std())
        }
    }
    return stats


def main():
    """Main preprocessing function."""
    parser = argparse.ArgumentParser(description='Preprocess datasets for GNN anomaly detection')
    parser.add_argument('--dataset', type=str, 
                       choices=['twitter', 'elliptic'],
                       help='Dataset to preprocess')
    parser.add_argument('--all', action='store_true',
                       help='Preprocess all datasets')
    
    args = parser.parse_args()
    
    print("=== GNN Anomaly Detection Data Preprocessing ===")
    
    # Create output directory
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.all:
        print("Preprocessing all datasets...")
        twitter_stats = preprocess_twitter_data()
        elliptic_stats = preprocess_elliptic_data()
        
        # Save combined statistics
        combined_stats = {
            'twitter': twitter_stats,
            'elliptic': elliptic_stats
        }
        with open(output_dir / "combined_stats.json", "w") as f:
            json.dump(combined_stats, f, indent=2, default=str)
            
    elif args.dataset == 'twitter':
        preprocess_twitter_data()
    elif args.dataset == 'elliptic':
        preprocess_elliptic_data()
    else:
        print("Please specify --dataset or --all")
        parser.print_help()
        return
    
    print("\n=== Preprocessing Complete ===")
    print("Processed data saved to data/processed/")
    print("Ready for training with: python train.py --dataset [twitter|elliptic]")


if __name__ == "__main__":
    main()
