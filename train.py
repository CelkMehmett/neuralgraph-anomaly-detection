"""
Training Script for Graph Neural Network Anomaly Detection

This script provides a modular training pipeline for both Twitter bot detection
and Elliptic financial fraud detection using the same GAT architecture.

Usage:
    python train.py --dataset twitter
    python train.py --dataset elliptic
    python train.py --dataset twitter --epochs 200 --lr 0.001
"""

import argparse
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import os
import time
from typing import Tuple, Dict

from data_loader import load_twitter_data, load_elliptic_data, get_data_statistics
from model import GATNet, create_model, model_summary


def setup_device() -> torch.device:
    """Setup and return the best available device (GPU or CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def split_data_masks(data: Data, train_ratio: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split data into training and test masks based on labeled nodes.
    
    Args:
        data: PyTorch Geometric Data object
        train_ratio: Ratio of labeled nodes to use for training
        
    Returns:
        Tuple of (train_mask, test_mask) tensors
    """
    # Get indices of labeled nodes (assuming -1 indicates unlabeled)
    labeled_mask = data.y >= 0
    labeled_indices = torch.where(labeled_mask)[0]
    
    # Shuffle and split
    n_labeled = len(labeled_indices)
    n_train = int(n_labeled * train_ratio)
    
    perm = torch.randperm(n_labeled)
    train_indices = labeled_indices[perm[:n_train]]
    test_indices = labeled_indices[perm[n_train:]]
    
    # Create masks
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    
    train_mask[train_indices] = True
    test_mask[test_indices] = True
    
    print(f"Data split: {len(train_indices)} training, {len(test_indices)} test samples")
    return train_mask, test_mask


def evaluate_model(model: GATNet, data: Data, mask: torch.Tensor, device: torch.device) -> Dict[str, float]:
    """
    Evaluate model performance on given data mask.
    
    Args:
        model: Trained GAT model
        data: PyTorch Geometric Data object
        mask: Boolean mask for evaluation nodes
        device: Device to run evaluation on
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    with torch.no_grad():
        # Move data to device
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        y = data.y.to(device)
        
        # Get predictions
        logits = model(x, edge_index)
        pred = logits.argmax(dim=1)
        prob = F.softmax(logits, dim=1)[:, 1]  # Probability of positive class
        
        # Calculate metrics on masked nodes
        y_true = y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()
        y_prob = prob[mask].cpu().numpy()
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='binary', zero_division=0),
        }
        
        # AUC-ROC only if both classes present
        if len(np.unique(y_true)) > 1:
            metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        else:
            metrics['auc_roc'] = 0.0
    
    return metrics


def train_epoch(model: GATNet, data: Data, train_mask: torch.Tensor, 
                optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: GAT model to train
        data: PyTorch Geometric Data object
        train_mask: Boolean mask for training nodes
        optimizer: Optimizer for training
        device: Device to run training on
        
    Returns:
        Training loss for the epoch
    """
    model.train()
    
    # Move data to device
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    
    optimizer.zero_grad()
    
    # Forward pass
    logits = model(x, edge_index)
    
    # Calculate loss only on training nodes
    loss = F.cross_entropy(logits[train_mask], y[train_mask])
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    return loss.item()


def train_model(model: GATNet, data: Data, train_mask: torch.Tensor, 
                test_mask: torch.Tensor, device: torch.device, 
                epochs: int = 100, lr: float = 0.01) -> Tuple[GATNet, Dict]:
    """
    Train the GAT model and evaluate performance.
    
    Args:
        model: GAT model to train
        data: PyTorch Geometric Data object
        train_mask: Boolean mask for training nodes
        test_mask: Boolean mask for test nodes
        device: Device to run training on
        epochs: Number of training epochs
        lr: Learning rate
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    # Training history
    history = {
        'train_loss': [],
        'train_metrics': [],
        'test_metrics': [],
        'epoch_time': []
    }
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Learning rate: {lr}")
    
    best_auc = 0.0
    best_epoch = 0
    
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        
        # Training
        train_loss = train_epoch(model, data, train_mask, optimizer, device)
        
        # Evaluation
        train_metrics = evaluate_model(model, data, train_mask, device)
        test_metrics = evaluate_model(model, data, test_mask, device)
        
        epoch_time = time.time() - epoch_start_time
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_metrics'].append(train_metrics)
        history['test_metrics'].append(test_metrics)
        history['epoch_time'].append(epoch_time)
        
        # Track best model
        if test_metrics['auc_roc'] > best_auc:
            best_auc = test_metrics['auc_roc']
            best_epoch = epoch
        
        # Print progress every 20 epochs
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {train_loss:.4f} | "
                  f"Train AUC: {train_metrics['auc_roc']:.4f} | "
                  f"Test AUC: {test_metrics['auc_roc']:.4f} | "
                  f"Time: {epoch_time:.2f}s")
    
    print(f"\nTraining completed!")
    print(f"Best test AUC-ROC: {best_auc:.4f} at epoch {best_epoch}")
    
    return model, history


def save_model(model: GATNet, dataset_name: str, history: Dict, save_dir: str = "models") -> None:
    """
    Save trained model and training history.
    
    Args:
        model: Trained GAT model
        dataset_name: Name of the dataset
        history: Training history dictionary
        save_dir: Directory to save model
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model state
    model_path = os.path.join(save_dir, f"gat_{dataset_name}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'dataset': dataset_name
    }, model_path)
    
    print(f"Model saved to {model_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train GAT model for anomaly detection')
    parser.add_argument('--dataset', type=str, required=True, 
                       choices=['twitter', 'elliptic'],
                       help='Dataset to train on (twitter or elliptic)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate (default: 0.01)')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Training data ratio (default: 0.8)')
    parser.add_argument('--save_model', action='store_true',
                       help='Save trained model')
    
    args = parser.parse_args()
    
    print(f"=== GAT Anomaly Detection Training ===")
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    
    # Setup device
    device = setup_device()
    
    # Load data
    print(f"\nLoading {args.dataset} data...")
    if args.dataset == 'twitter':
        data = load_twitter_data()
    elif args.dataset == 'elliptic':
        data = load_elliptic_data()
    
    # Print data statistics
    get_data_statistics(data, args.dataset.capitalize())
    
    # Create and initialize model
    model = create_model(args.dataset, data)
    model_summary(model)
    
    # Move model to device
    model = model.to(device)
    
    # Split data
    train_mask, test_mask = split_data_masks(data, args.train_ratio)
    
    # Train model
    trained_model, history = train_model(
        model, data, train_mask, test_mask, device, 
        args.epochs, args.lr
    )
    
    # Final evaluation
    final_test_metrics = evaluate_model(trained_model, data, test_mask, device)
    print(f"\n=== Final Test Results ===")
    for metric, value in final_test_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    
    # Save model if requested
    if args.save_model:
        save_model(trained_model, args.dataset, history)
    
    print(f"\nTraining completed for {args.dataset} dataset!")


if __name__ == "__main__":
    main()
