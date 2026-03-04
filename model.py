"""
Graph Attention Network Model for Anomaly Detection

This module implements a Graph Attention Network (GAT) model that can be used
for both social media bot detection and financial fraud detection tasks.
The same architecture is applied to both domains for comparative analysis.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from typing import Optional


class GATNet(torch.nn.Module):
    """
    Graph Attention Network for anomaly detection.
    
    This model uses two GAT layers to learn node representations for
    binary classification tasks (anomaly vs normal).
    
    Architecture:
    - Input Layer: GAT convolution with attention mechanism
    - Hidden Layer: GAT convolution with attention mechanism  
    - Output Layer: Linear classification layer
    
    Args:
        in_channels (int): Number of input node features
        hidden_channels (int): Number of hidden units
        out_channels (int): Number of output classes (2 for binary classification)
        heads (int): Number of attention heads (default: 8)
        dropout (float): Dropout probability (default: 0.6)
    """
    
    def __init__(self, 
                 in_channels: int, 
                 hidden_channels: int, 
                 out_channels: int = 2,
                 heads: int = 8,
                 dropout: float = 0.6):
        super(GATNet, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        
        # First GAT layer with multi-head attention
        self.gat1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            dropout=dropout,
            concat=True  # Concatenate multi-head outputs
        )
        
        # Second GAT layer
        # Input dimension is hidden_channels * heads due to concatenation
        self.gat2 = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=hidden_channels,
            heads=1,  # Single head for final layer
            dropout=dropout,
            concat=False
        )
        
        # Classification layer
        self.classifier = torch.nn.Linear(hidden_channels, out_channels)
        
        # Initialize weights
        self.reset_parameters()
    
    def reset_parameters(self):
        """Reset model parameters using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
    
    def forward(self, 
                x: torch.Tensor, 
                edge_index: torch.Tensor,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of the GAT model.
        
        Args:
            x: Node feature matrix of shape [num_nodes, in_channels]
            edge_index: Edge index tensor of shape [2, num_edges]
            edge_attr: Optional edge attributes (not used in this implementation)
            
        Returns:
            Logits tensor of shape [num_nodes, out_channels]
        """
        # First GAT layer with ELU activation and dropout
        x = self.gat1(x, edge_index, edge_attr)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Second GAT layer with ELU activation and dropout
        x = self.gat2(x, edge_index, edge_attr)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Classification layer
        x = self.classifier(x)
        
        return x
    
    def predict(self, 
                x: torch.Tensor, 
                edge_index: torch.Tensor,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Make predictions using the model.
        
        Args:
            x: Node feature matrix
            edge_index: Edge index tensor
            edge_attr: Optional edge attributes
            
        Returns:
            Predicted class labels tensor of shape [num_nodes]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index, edge_attr)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def predict_proba(self, 
                      x: torch.Tensor, 
                      edge_index: torch.Tensor,
                      edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get prediction probabilities.
        
        Args:
            x: Node feature matrix
            edge_index: Edge index tensor
            edge_attr: Optional edge attributes
            
        Returns:
            Probability tensor of shape [num_nodes, num_classes]
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index, edge_attr)
            probabilities = F.softmax(logits, dim=1)
        return probabilities
    
    def get_embeddings(self, 
                       x: torch.Tensor, 
                       edge_index: torch.Tensor,
                       edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Extract node embeddings from the second GAT layer.
        
        Args:
            x: Node feature matrix
            edge_index: Edge index tensor
            edge_attr: Optional edge attributes
            
        Returns:
            Node embeddings tensor of shape [num_nodes, hidden_channels]
        """
        self.eval()
        with torch.no_grad():
            # First GAT layer
            x = self.gat1(x, edge_index, edge_attr)
            x = F.elu(x)
            
            # Second GAT layer (before classification)
            embeddings = self.gat2(x, edge_index, edge_attr)
            embeddings = F.elu(embeddings)
            
        return embeddings


def create_model(dataset_name: str, data: Data) -> GATNet:
    """
    Create a GAT model with appropriate dimensions for the dataset.
    
    Args:
        dataset_name: Name of the dataset ('twitter' or 'elliptic')
        data: PyTorch Geometric Data object
        
    Returns:
        Configured GATNet model
    """
    in_channels = data.num_features
    hidden_channels = 64  # Default hidden dimension
    
    # Adjust hidden channels based on dataset size
    if dataset_name == "twitter":
        hidden_channels = 32  # Smaller for Twitter
    elif dataset_name == "elliptic":
        hidden_channels = 128  # Larger for Elliptic
    
    model = GATNet(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=2,  # Binary classification
        heads=8,
        dropout=0.6
    )
    
    print(f"Created GAT model for {dataset_name}:")
    print(f"  Input channels: {in_channels}")
    print(f"  Hidden channels: {hidden_channels}")
    print(f"  Attention heads: 8")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    return model


def model_summary(model: GATNet) -> None:
    """
    Print a summary of the model architecture and parameters.
    
    Args:
        model: GATNet model instance
    """
    print("\n=== Model Summary ===")
    print(f"Model: {model.__class__.__name__}")
    print(f"Input channels: {model.in_channels}")
    print(f"Hidden channels: {model.hidden_channels}")
    print(f"Output channels: {model.out_channels}")
    print(f"Attention heads: {model.heads}")
    print(f"Dropout: {model.dropout}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nLayer details:")
    for name, module in model.named_modules():
        if isinstance(module, (GATConv, torch.nn.Linear)):
            print(f"  {name}: {module}")
