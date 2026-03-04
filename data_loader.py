"""
Data Loader Module for Social Network and Financial Fraud Detection

This module provides functions to load and preprocess data from two different domains:
1. Twitter social media data for bot detection
2. Elliptic Bitcoin transaction data for financial fraud detection

Both functions return torch_geometric.data.Data objects with standardized format.
"""

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


def load_twitter_data(nodes_file: str = "data/raw/twitter/twitter_nodes.csv", 
                      edges_file: str = "data/raw/twitter/twitter_edges.csv") -> Data:
    """
    Load Twitter social media data for bot detection.
    
    In Twitter network:
    - Nodes represent Twitter accounts (users)
    - Edges represent follower/following relationships or mentions
    - Features may include account metadata, tweet patterns, temporal activity
    - Labels: 0 = human, 1 = bot
    
    Args:
        nodes_file: Path to CSV file containing node features and labels
        edges_file: Path to CSV file containing edge connections
        
    Returns:
        torch_geometric.data.Data object with x, edge_index, and y attributes
    """
    try:
        # Load node features and labels
        nodes_df = pd.read_csv(nodes_file)
        edges_df = pd.read_csv(edges_file)
        
        # Extract features (excluding ID and label columns)
        feature_columns = [col for col in nodes_df.columns 
                          if col not in ['user_id', 'label', 'node_id', 'id']]
        
        # Standardize features
        scaler = StandardScaler()
        node_features = scaler.fit_transform(nodes_df[feature_columns].values)
        
        # Convert to torch tensors
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Create edge index from edge list
        # Assuming edges_df has 'source' and 'target' columns
        edge_index = torch.tensor([edges_df['source'].values, 
                                  edges_df['target'].values], dtype=torch.long)
        
        # Extract labels (0: human, 1: bot)
        if 'label' in nodes_df.columns:
            y = torch.tensor(nodes_df['label'].values, dtype=torch.long)
        else:
            # If no labels provided, create dummy labels
            y = torch.zeros(len(nodes_df), dtype=torch.long)
        
        # Create PyTorch Geometric Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        
        print(f"Twitter data loaded: {data.num_nodes} nodes, {data.num_edges} edges")
        print(f"Feature dimension: {data.num_features}")
        print(f"Bot ratio: {y.float().mean().item():.3f}")
        
        return data
        
    except FileNotFoundError as e:
        print(f"Error loading Twitter data: {e}")
        print("Please download Twitter dataset and place it in data/raw/twitter/")
        print("Expected files: twitter_nodes.csv, twitter_edges.csv")
        raise FileNotFoundError("Twitter dataset not found. Please run download_data.py first.")


def load_elliptic_data(nodes_file: str = "data/raw/elliptic/elliptic_nodes.csv", 
                       edges_file: str = "data/raw/elliptic/elliptic_edges.csv") -> Data:
    """
    Load Elliptic Bitcoin transaction data for financial fraud detection.
    
    In Elliptic network:
    - Nodes represent Bitcoin transactions
    - Edges represent transaction flow (input/output relationships)
    - Features include transaction amounts, timestamps, and aggregated behavior patterns
    - Labels: 0 = legitimate, 1 = fraudulent
    
    Args:
        nodes_file: Path to CSV file containing transaction features and labels
        edges_file: Path to CSV file containing transaction relationships
        
    Returns:
        torch_geometric.data.Data object with x, edge_index, and y attributes
    """
    try:
        # Load transaction features and labels
        nodes_df = pd.read_csv(nodes_file)
        edges_df = pd.read_csv(edges_file)
        
        # Extract features (excluding ID and label columns)
        feature_columns = [col for col in nodes_df.columns 
                          if col not in ['tx_id', 'label', 'node_id', 'id', 'timestamp']]
        
        # Standardize features
        scaler = StandardScaler()
        node_features = scaler.fit_transform(nodes_df[feature_columns].values)
        
        # Convert to torch tensors
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Create edge index from transaction flow
        # Assuming edges_df has 'source_tx' and 'target_tx' columns
        edge_index = torch.tensor([edges_df['source_tx'].values, 
                                  edges_df['target_tx'].values], dtype=torch.long)
        
        # Extract labels (0: legitimate, 1: fraudulent, 2: unknown)
        if 'label' in nodes_df.columns:
            # Filter out unknown labels (2) and convert to binary (0: legitimate, 1: fraudulent)
            y = torch.tensor(nodes_df['label'].values, dtype=torch.long)
            # Keep only 0 and 1, filter out 2 (unknown)
            valid_mask = y != 2
            y = y[valid_mask]
            # Also need to filter features and edges accordingly
            x = x[valid_mask]
            # Create node mapping for edges
            node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(torch.where(valid_mask)[0].tolist())}
            
            # Remap edges
            if len(edge_index) > 0:
                new_edge_list = []
                for i in range(edge_index.shape[1]):
                    source, target = edge_index[0, i].item(), edge_index[1, i].item()
                    if source in node_mapping and target in node_mapping:
                        new_edge_list.append([node_mapping[source], node_mapping[target]])
                
                if new_edge_list:
                    edge_index = torch.tensor(new_edge_list, dtype=torch.long).t()
                else:
                    edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            # If no labels provided, create dummy labels
            y = torch.zeros(len(nodes_df), dtype=torch.long)
        
        # Create PyTorch Geometric Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        
        print(f"Elliptic data loaded: {data.num_nodes} nodes, {data.num_edges} edges")
        print(f"Feature dimension: {data.num_features}")
        print(f"Fraud ratio: {y.float().mean().item():.3f}")
        
        return data
        
    except FileNotFoundError as e:
        print(f"Error loading Elliptic data: {e}")
        print("Please download Elliptic dataset and place it in data/raw/elliptic/")
        print("Expected files: elliptic_nodes.csv, elliptic_edges.csv")
        raise FileNotFoundError("Elliptic dataset not found. Please run download_data.py first.")


def get_data_statistics(data: Data, dataset_name: str) -> None:
    """
    Print basic statistics about the loaded dataset.
    
    Args:
        data: PyTorch Geometric Data object
        dataset_name: Name of the dataset for reporting
    """
    print(f"\n=== {dataset_name} Dataset Statistics ===")
    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_edges}")
    print(f"Number of features: {data.num_features}")
    print(f"Number of classes: {len(torch.unique(data.y))}")
    print(f"Class distribution: {torch.bincount(data.y)}")
    print(f"Edge density: {data.num_edges / (data.num_nodes * (data.num_nodes - 1)):.6f}")
    
    if hasattr(data, 'x'):
        print(f"Feature statistics - Mean: {data.x.mean(dim=0).mean().item():.4f}")
        print(f"Feature statistics - Std: {data.x.std(dim=0).mean().item():.4f}")
