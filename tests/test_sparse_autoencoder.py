"""Tests for Sparse Autoencoder model."""

import pytest
import torch

from speech_sae.models.sparse_autoencoder import SparseAutoencoder


class TestSparseAutoencoder:
    """Test suite for SparseAutoencoder."""
    
    def test_init(self):
        """Test initialization of SAE."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        assert sae.input_dim == 512
        assert sae.hidden_dim == 2048
        assert sae.sparsity_coef == 1e-3
        assert not sae.tied_weights
    
    def test_init_tied_weights(self):
        """Test initialization with tied weights."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048, tied_weights=True)
        
        assert sae.tied_weights
        assert sae.decoder is None
    
    def test_encode(self):
        """Test encoding produces correct output shape."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        encoded = sae.encode(x)
        
        assert encoded.shape == (16, 2048)
        assert (encoded >= 0).all()  # ReLU output should be non-negative
    
    def test_decode(self):
        """Test decoding produces correct output shape."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        z = torch.randn(16, 2048)
        decoded = sae.decode(z)
        
        assert decoded.shape == (16, 512)
    
    def test_decode_tied_weights(self):
        """Test decoding with tied weights."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048, tied_weights=True)
        
        z = torch.randn(16, 2048)
        decoded = sae.decode(z)
        
        assert decoded.shape == (16, 512)
    
    def test_forward(self):
        """Test forward pass returns correct outputs."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        reconstructed, encoded = sae(x)
        
        assert reconstructed.shape == x.shape
        assert encoded.shape == (16, 2048)
    
    def test_compute_loss(self):
        """Test loss computation."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        reconstructed, encoded = sae(x)
        losses = sae.compute_loss(x, reconstructed, encoded)
        
        assert "total_loss" in losses
        assert "reconstruction_loss" in losses
        assert "sparsity_loss" in losses
        assert losses["total_loss"] == losses["reconstruction_loss"] + losses["sparsity_loss"]
    
    def test_get_feature_activations(self):
        """Test getting feature activations."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        
        # Get all activations
        all_activations = sae.get_feature_activations(x)
        assert all_activations.shape == (16, 2048)
        
        # Get single feature activation
        single_activation = sae.get_feature_activations(x, feature_idx=0)
        assert single_activation.shape == (16,)
    
    def test_get_feature_importance(self):
        """Test getting top-k important features."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        values, indices = sae.get_feature_importance(x, top_k=10)
        
        assert values.shape == (16, 10)
        assert indices.shape == (16, 10)
    
    def test_get_decoder_directions(self):
        """Test getting decoder directions."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        directions = sae.get_decoder_directions()
        
        assert directions.shape == (2048, 512)
    
    def test_reconstruct_with_ablation(self):
        """Test reconstruction with feature ablation."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512)
        ablate_indices = torch.tensor([0, 1, 2])
        
        reconstructed = sae.reconstruct_with_ablation(x, ablate_indices)
        
        assert reconstructed.shape == x.shape
    
    def test_save_load(self, tmp_path):
        """Test saving and loading model."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048, sparsity_coef=0.01)
        
        # Save
        save_path = tmp_path / "sae.pt"
        sae.save(str(save_path))
        
        # Load
        loaded_sae = SparseAutoencoder.load(str(save_path))
        
        assert loaded_sae.input_dim == sae.input_dim
        assert loaded_sae.hidden_dim == sae.hidden_dim
        assert loaded_sae.sparsity_coef == sae.sparsity_coef
        
        # Check weights are the same
        x = torch.randn(16, 512)
        orig_out, _ = sae(x)
        loaded_out, _ = loaded_sae(x)
        
        assert torch.allclose(orig_out, loaded_out)
    
    def test_gradient_flow(self):
        """Test that gradients flow correctly."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        
        x = torch.randn(16, 512, requires_grad=True)
        reconstructed, encoded = sae(x)
        losses = sae.compute_loss(x, reconstructed, encoded)
        
        losses["total_loss"].backward()
        
        # Check encoder gradients
        assert sae.encoder.weight.grad is not None
        assert sae.encoder.bias.grad is not None
        
        # Check decoder gradients
        assert sae.decoder.weight.grad is not None
        assert sae.decoder.bias.grad is not None
