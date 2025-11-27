"""Sparse Autoencoder for feature extraction and interpretability.

This module implements a Sparse Autoencoder (SAE) for extracting interpretable
features from ASR model activations, enabling mechanistic interpretability
of speech features like age, gender, emotion, and accent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any


class SparseAutoencoder(nn.Module):
    """Sparse Autoencoder for extracting interpretable features from ASR activations.
    
    The SAE learns a sparse overcomplete representation of the input activations,
    enabling interpretation of individual features in the learned basis.
    
    Attributes:
        input_dim: Dimension of input activations.
        hidden_dim: Dimension of sparse hidden representation.
        sparsity_coef: Coefficient for L1 sparsity penalty.
        encoder: Linear layer for encoding.
        decoder: Linear layer for decoding.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        sparsity_coef: float = 1e-3,
        tied_weights: bool = False,
    ):
        """Initialize the Sparse Autoencoder.
        
        Args:
            input_dim: Dimension of input activations from ASR model.
            hidden_dim: Dimension of sparse hidden representation (typically larger).
            sparsity_coef: Coefficient for L1 sparsity penalty on activations.
            tied_weights: Whether to tie encoder and decoder weights.
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.sparsity_coef = sparsity_coef
        self.tied_weights = tied_weights
        
        # Encoder with bias
        self.encoder = nn.Linear(input_dim, hidden_dim)
        
        # Decoder - optionally tied to encoder
        # Note: When tied_weights=True, we use encoder weights transposed with a separate
        # decoder_bias parameter. When tied_weights=False, the decoder has its own
        # weights and bias via nn.Linear.
        if tied_weights:
            self.decoder = None  # Will use encoder weights transposed
            # Learnable bias for tied-weight decoder
            self.decoder_bias = nn.Parameter(torch.zeros(input_dim))
        else:
            self.decoder = nn.Linear(hidden_dim, input_dim)
            # Register decoder_bias as None for consistency in state_dict
            self.register_buffer('decoder_bias', None)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        
        if self.decoder is not None:
            nn.init.xavier_uniform_(self.decoder.weight)
            nn.init.zeros_(self.decoder.bias)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input activations to sparse representation.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            
        Returns:
            Sparse encoded representation of shape (batch_size, hidden_dim).
        """
        return F.relu(self.encoder(x))
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode sparse representation back to input space.
        
        Args:
            z: Sparse representation of shape (batch_size, hidden_dim).
            
        Returns:
            Reconstructed tensor of shape (batch_size, input_dim).
        """
        if self.tied_weights:
            return F.linear(z, self.encoder.weight.t()) + self.decoder_bias
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the autoencoder.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            
        Returns:
            Tuple of (reconstructed, encoded) tensors.
        """
        encoded = self.encode(x)
        reconstructed = self.decode(encoded)
        return reconstructed, encoded
    
    def compute_loss(
        self,
        x: torch.Tensor,
        reconstructed: torch.Tensor,
        encoded: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss with reconstruction and sparsity components.
        
        Args:
            x: Original input tensor.
            reconstructed: Reconstructed tensor from decoder.
            encoded: Sparse encoded representation.
            
        Returns:
            Dictionary containing total_loss, reconstruction_loss, and sparsity_loss.
        """
        # Reconstruction loss (MSE)
        reconstruction_loss = F.mse_loss(reconstructed, x)
        
        # L1 sparsity penalty on activations
        sparsity_loss = self.sparsity_coef * torch.mean(torch.abs(encoded))
        
        total_loss = reconstruction_loss + sparsity_loss
        
        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "sparsity_loss": sparsity_loss,
        }
    
    def get_feature_activations(
        self,
        x: torch.Tensor,
        feature_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Get activations for specific features or all features.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            feature_idx: Optional index of specific feature to get. If None, returns all.
            
        Returns:
            Feature activations tensor.
        """
        encoded = self.encode(x)
        if feature_idx is not None:
            return encoded[:, feature_idx]
        return encoded
    
    def get_feature_importance(
        self,
        x: torch.Tensor,
        top_k: int = 10,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get the top-k most important features for the input.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            top_k: Number of top features to return.
            
        Returns:
            Tuple of (values, indices) for top-k features.
        """
        encoded = self.encode(x)
        return torch.topk(encoded, k=top_k, dim=-1)
    
    def get_decoder_directions(self) -> torch.Tensor:
        """Get the decoder weight directions (feature directions in input space).
        
        Returns:
            Decoder weight matrix of shape (hidden_dim, input_dim).
        """
        if self.tied_weights:
            return self.encoder.weight.data
        return self.decoder.weight.data.t()
    
    @torch.no_grad()
    def reconstruct_with_ablation(
        self,
        x: torch.Tensor,
        ablate_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct input with specific features ablated (set to zero).
        
        Args:
            x: Input tensor of shape (batch_size, input_dim).
            ablate_indices: Indices of features to ablate.
            
        Returns:
            Reconstructed tensor with ablated features.
        """
        encoded = self.encode(x)
        encoded[:, ablate_indices] = 0
        return self.decode(encoded)
    
    def save(self, path: str) -> None:
        """Save model state to file.
        
        Args:
            path: Path to save the model.
        """
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "sparsity_coef": self.sparsity_coef,
                "tied_weights": self.tied_weights,
            }
        }, path)
    
    @classmethod
    def load(cls, path: str, map_location: Optional[str] = None) -> "SparseAutoencoder":
        """Load model from file.
        
        Args:
            path: Path to load the model from.
            map_location: Device mapping location.
            
        Returns:
            Loaded SparseAutoencoder instance.
        """
        checkpoint = torch.load(path, map_location=map_location)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model
