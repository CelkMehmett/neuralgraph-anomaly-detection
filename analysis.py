"""
Comparative Analysis Script for Graph Neural Network Anomaly Detection

This script performs comparative analysis between Twitter bot detection and
Elliptic financial fraud detection using trained GAT models.

The analysis focuses on graph structure metrics of predicted anomalous subgraphs
to understand how anomalies manifest differently in social vs financial networks.

Usage:
    python analysis.py --dataset twitter
    python analysis.py --dataset elliptic
    python analysis.py --compare  # Compare both datasets
"""

import argparse
import torch
import torch.nn.functional as F
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.utils import to_networkx
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional
import os
import json

from data_loader import load_twitter_data, load_elliptic_data
from model import GATNet, create_model


def setup_device() -> torch.device:
    """Setup and return the best available device (GPU or CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def load_trained_model(model_path: str, dataset_name: str, data: Data, device: torch.device) -> GATNet:
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to the saved model checkpoint
        dataset_name: Name of the dataset
        data: PyTorch Geometric Data object
        device: Device to load model on
        
    Returns:
        Loaded GATNet model
    """
    if not os.path.exists(model_path):
        print(f"Model checkpoint not found at {model_path}")
        print("Creating and training a new model...")
        from train import train_model, split_data_masks
        
        # Create new model
        model = create_model(dataset_name, data)
        model = model.to(device)
        
        # Train for quick evaluation (fewer epochs)
        train_mask, test_mask = split_data_masks(data, train_ratio=0.8)
        trained_model, _ = train_model(model, data, train_mask, test_mask, device, epochs=50, lr=0.01)
        return trained_model
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model = create_model(dataset_name, data)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded trained model from {model_path}")
    return model


def get_anomaly_predictions(model: GATNet, data: Data, device: torch.device, 
                           threshold: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get anomaly predictions from trained model.
    
    Args:
        model: Trained GAT model
        data: PyTorch Geometric Data object
        device: Device to run inference on
        threshold: Classification threshold for anomaly detection
        
    Returns:
        Tuple of (predictions, probabilities) tensors
    """
    model.eval()
    with torch.no_grad():
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        
        # Get model outputs
        logits = model(x, edge_index)
        probabilities = F.softmax(logits, dim=1)[:, 1]  # Probability of anomaly
        predictions = (probabilities >= threshold).long()
    
    return predictions, probabilities


def create_anomaly_subgraph(data: Data, anomaly_mask: torch.Tensor) -> nx.Graph:
    """
    Create a subgraph containing only anomalous nodes and their connections.
    
    Args:
        data: PyTorch Geometric Data object
        anomaly_mask: Boolean mask for anomalous nodes
        
    Returns:
        NetworkX graph of anomalous subgraph
    """
    # Convert to NetworkX graph
    G = to_networkx(data, to_undirected=True)
    
    # Get anomalous node indices
    anomalous_nodes = torch.where(anomaly_mask)[0].tolist()
    
    # Extract subgraph with only anomalous nodes
    if anomalous_nodes:
        anomaly_subgraph = G.subgraph(anomalous_nodes)
    else:
        anomaly_subgraph = nx.Graph()
    
    return anomaly_subgraph


def calculate_graph_metrics(G: nx.Graph) -> Dict[str, float]:
    """
    Calculate various graph structure metrics.
    
    Args:
        G: NetworkX graph
        
    Returns:
        Dictionary of graph metrics
    """
    if G.number_of_nodes() == 0:
        return {
            'density': 0.0,
            'avg_clustering': 0.0,
            'num_nodes': 0,
            'num_edges': 0,
            'avg_degree': 0.0,
            'connected_components': 0
        }
    
    metrics = {}
    
    # Basic metrics
    metrics['num_nodes'] = G.number_of_nodes()
    metrics['num_edges'] = G.number_of_edges()
    
    # Density
    metrics['density'] = nx.density(G)
    
    # Average clustering coefficient
    try:
        metrics['avg_clustering'] = nx.average_clustering(G)
    except:
        metrics['avg_clustering'] = 0.0
    
    # Average degree
    degrees = [d for n, d in G.degree()]
    metrics['avg_degree'] = np.mean(degrees) if degrees else 0.0
    
    # Number of connected components
    metrics['connected_components'] = nx.number_connected_components(G)
    
    # Additional metrics for larger graphs
    if G.number_of_nodes() > 1:
        try:
            # Diameter (for connected graphs)
            if nx.is_connected(G):
                metrics['diameter'] = nx.diameter(G)
            else:
                metrics['diameter'] = float('inf')
        except:
            metrics['diameter'] = float('inf')
        
        # Average shortest path length
        try:
            if nx.is_connected(G) and G.number_of_nodes() < 1000:  # Avoid computation on large graphs
                metrics['avg_path_length'] = nx.average_shortest_path_length(G)
            else:
                metrics['avg_path_length'] = float('nan')
        except:
            metrics['avg_path_length'] = float('nan')
    
    return metrics


def analyze_anomaly_patterns(data: Data, predictions: torch.Tensor, 
                           probabilities: torch.Tensor, dataset_name: str) -> Dict:
    """
    Analyze patterns in predicted anomalies.
    
    Args:
        data: PyTorch Geometric Data object
        predictions: Model predictions
        probabilities: Model prediction probabilities
        dataset_name: Name of the dataset
        
    Returns:
        Analysis results dictionary
    """
    results = {
        'dataset': dataset_name,
        'total_nodes': data.num_nodes,
        'predicted_anomalies': predictions.sum().item(),
        'anomaly_ratio': predictions.float().mean().item(),
        'avg_anomaly_probability': probabilities.mean().item(),
        'probability_distribution': {
            'mean': probabilities.mean().item(),
            'std': probabilities.std().item(),
            'min': probabilities.min().item(),
            'max': probabilities.max().item()
        }
    }
    
    # Create anomaly subgraph
    anomaly_mask = predictions == 1
    anomaly_subgraph = create_anomaly_subgraph(data, anomaly_mask)
    
    # Calculate graph metrics for anomaly subgraph
    anomaly_metrics = calculate_graph_metrics(anomaly_subgraph)
    results['anomaly_subgraph_metrics'] = anomaly_metrics
    
    # Calculate metrics for normal subgraph for comparison
    normal_mask = predictions == 0
    normal_subgraph = create_anomaly_subgraph(data, normal_mask)
    normal_metrics = calculate_graph_metrics(normal_subgraph)
    results['normal_subgraph_metrics'] = normal_metrics
    
    return results


def print_analysis_results(results: Dict) -> None:
    """
    Print formatted analysis results.
    
    Args:
        results: Analysis results dictionary
    """
    dataset_name = results['dataset'].capitalize()
    
    print(f"\n=== {dataset_name} Anomaly Analysis Results ===")
    print(f"Total nodes: {results['total_nodes']}")
    print(f"Predicted anomalies: {results['predicted_anomalies']}")
    print(f"Anomaly ratio: {results['anomaly_ratio']:.3f}")
    print(f"Average anomaly probability: {results['avg_anomaly_probability']:.3f}")
    
    print(f"\nAnomaly Subgraph Metrics:")
    anomaly_metrics = results['anomaly_subgraph_metrics']
    print(f"  Nodes: {anomaly_metrics['num_nodes']}")
    print(f"  Edges: {anomaly_metrics['num_edges']}")
    print(f"  Density: {anomaly_metrics['density']:.6f}")
    print(f"  Avg clustering: {anomaly_metrics['avg_clustering']:.6f}")
    print(f"  Avg degree: {anomaly_metrics['avg_degree']:.3f}")
    print(f"  Connected components: {anomaly_metrics['connected_components']}")
    
    print(f"\nNormal Subgraph Metrics:")
    normal_metrics = results['normal_subgraph_metrics']
    print(f"  Nodes: {normal_metrics['num_nodes']}")
    print(f"  Edges: {normal_metrics['num_edges']}")
    print(f"  Density: {normal_metrics['density']:.6f}")
    print(f"  Avg clustering: {normal_metrics['avg_clustering']:.6f}")
    print(f"  Avg degree: {normal_metrics['avg_degree']:.3f}")
    print(f"  Connected components: {normal_metrics['connected_components']}")


def compare_datasets(twitter_results: Dict, elliptic_results: Dict) -> None:
    """
    Perform comparative analysis between Twitter and Elliptic results.
    
    Args:
        twitter_results: Analysis results for Twitter dataset
        elliptic_results: Analysis results for Elliptic dataset
    """
    print(f"\n=== Comparative Analysis: Twitter vs Elliptic ===")
    
    # Anomaly ratios
    print(f"Anomaly Detection Comparison:")
    print(f"  Twitter anomaly ratio: {twitter_results['anomaly_ratio']:.3f}")
    print(f"  Elliptic anomaly ratio: {elliptic_results['anomaly_ratio']:.3f}")
    
    # Anomaly subgraph density comparison
    twitter_density = twitter_results['anomaly_subgraph_metrics']['density']
    elliptic_density = elliptic_results['anomaly_subgraph_metrics']['density']
    
    print(f"\nAnomaly Subgraph Density Comparison:")
    print(f"  Twitter anomaly network density: {twitter_density:.6f}")
    print(f"  Elliptic anomaly network density: {elliptic_density:.6f}")
    
    if twitter_density > elliptic_density:
        if elliptic_density > 0:
            print(f"  Twitter anomalies form {twitter_density/elliptic_density:.2f}x denser networks")
        else:
            print(f"  Twitter anomalies form denser networks (density: {twitter_density:.6f})")
            print(f"  No anomalies detected in Elliptic network")
    elif elliptic_density > 0:
        if twitter_density > 0:
            print(f"  Elliptic anomalies form {elliptic_density/twitter_density:.2f}x denser networks")
        else:
            print(f"  Elliptic anomalies form denser networks (density: {elliptic_density:.6f})")
            print(f"  No anomalies detected in Twitter network")
    else:
        print(f"  No anomalies detected in either network")
    
    # Clustering coefficient comparison
    twitter_clustering = twitter_results['anomaly_subgraph_metrics']['avg_clustering']
    elliptic_clustering = elliptic_results['anomaly_subgraph_metrics']['avg_clustering']
    
    print(f"\nAnomaly Subgraph Clustering Comparison:")
    print(f"  Twitter anomaly network clustering: {twitter_clustering:.6f}")
    print(f"  Elliptic anomaly network clustering: {elliptic_clustering:.6f}")
    
    # Interpretation
    print(f"\nInterpretation:")
    if twitter_density > elliptic_density:
        print(f"  • Twitter bots tend to form more interconnected, dense networks")
        print(f"  • Suggests coordinated behavior and mutual following patterns")
    else:
        print(f"  • Financial fraud transactions tend to form more interconnected networks")
        print(f"  • Suggests complex money laundering schemes with multiple transaction paths")
    
    if twitter_clustering > elliptic_clustering:
        print(f"  • Twitter anomalies show higher local clustering (triadic relationships)")
        print(f"  • Indicates bot networks with strong local coordination")
    else:
        print(f"  • Financial anomalies show higher local clustering")
        print(f"  • Indicates circular transaction patterns and fraud rings")


def save_analysis_results(results: Dict, filename: str) -> None:
    """
    Save analysis results to JSON file.
    
    Args:
        results: Analysis results dictionary
        filename: Output filename
    """
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Analysis results saved to {filename}")


def visualize_anomaly_subgraph(data: Data, predictions: torch.Tensor, 
                              dataset_name: str, save_path: Optional[str] = None) -> None:
    """
    Visualize the anomaly subgraph.
    
    Args:
        data: PyTorch Geometric Data object
        predictions: Model predictions
        dataset_name: Name of the dataset
        save_path: Path to save visualization
    """
    anomaly_mask = predictions == 1
    anomaly_subgraph = create_anomaly_subgraph(data, anomaly_mask)
    
    if anomaly_subgraph.number_of_nodes() == 0:
        print(f"No anomalies found to visualize for {dataset_name}")
        return
    
    plt.figure(figsize=(12, 8))
    
    # Create layout
    if anomaly_subgraph.number_of_nodes() < 100:
        pos = nx.spring_layout(anomaly_subgraph, k=1, iterations=50)
    else:
        pos = nx.kamada_kawai_layout(anomaly_subgraph)
    
    # Draw the graph
    nx.draw(anomaly_subgraph, pos, 
            node_color='red', 
            node_size=50,
            edge_color='black',
            width=0.5,
            alpha=0.7,
            with_labels=False)
    
    plt.title(f"Anomaly Subgraph - {dataset_name.capitalize()}\n"
              f"Nodes: {anomaly_subgraph.number_of_nodes()}, "
              f"Density: {nx.density(anomaly_subgraph):.4f}")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()


def analyze_single_dataset(dataset_name: str, device: torch.device, 
                         threshold: float = 0.5, visualize: bool = False) -> Dict:
    """
    Analyze a single dataset for anomaly patterns.
    
    Args:
        dataset_name: Name of the dataset ('twitter' or 'elliptic')
        device: Device to run analysis on
        threshold: Classification threshold
        visualize: Whether to create visualizations
        
    Returns:
        Analysis results dictionary
    """
    print(f"\nAnalyzing {dataset_name} dataset...")
    
    # Load data
    if dataset_name == 'twitter':
        data = load_twitter_data()
    elif dataset_name == 'elliptic':
        data = load_elliptic_data()
    
    # Load or create trained model
    model_path = f"models/gat_{dataset_name}.pth"
    model = load_trained_model(model_path, dataset_name, data, device)
    
    # Get predictions
    predictions, probabilities = get_anomaly_predictions(model, data, device, threshold)
    
    # Analyze patterns
    results = analyze_anomaly_patterns(data, predictions, probabilities, dataset_name)
    
    # Print results
    print_analysis_results(results)
    
    # Save results
    save_analysis_results(results, f"analysis_results_{dataset_name}.json")
    
    # Visualize if requested
    if visualize:
        visualize_anomaly_subgraph(data, predictions, dataset_name, 
                                  f"anomaly_subgraph_{dataset_name}.png")
    
    return results


def main():
    """Main analysis function."""
    parser = argparse.ArgumentParser(description='Analyze GAT anomaly detection results')
    parser.add_argument('--dataset', type=str, 
                       choices=['twitter', 'elliptic'],
                       help='Dataset to analyze (twitter or elliptic)')
    parser.add_argument('--compare', action='store_true',
                       help='Compare both datasets')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold (default: 0.5)')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualizations')
    
    args = parser.parse_args()
    
    print("=== GAT Anomaly Detection Analysis ===")
    
    # Setup device
    device = setup_device()
    
    if args.compare:
        # Analyze both datasets
        twitter_results = analyze_single_dataset('twitter', device, args.threshold, args.visualize)
        elliptic_results = analyze_single_dataset('elliptic', device, args.threshold, args.visualize)
        
        # Comparative analysis
        compare_datasets(twitter_results, elliptic_results)
        
        # Save combined results
        combined_results = {
            'twitter': twitter_results,
            'elliptic': elliptic_results,
            'comparison': {
                'density_ratio': twitter_results['anomaly_subgraph_metrics']['density'] / 
                               max(elliptic_results['anomaly_subgraph_metrics']['density'], 1e-6),
                'clustering_ratio': twitter_results['anomaly_subgraph_metrics']['avg_clustering'] / 
                                  max(elliptic_results['anomaly_subgraph_metrics']['avg_clustering'], 1e-6)
            }
        }
        save_analysis_results(combined_results, "comparative_analysis_results.json")
        
    elif args.dataset:
        # Analyze single dataset
        analyze_single_dataset(args.dataset, device, args.threshold, args.visualize)
    
    else:
        print("Please specify either --dataset or --compare")
        parser.print_help()


if __name__ == "__main__":
    main()
