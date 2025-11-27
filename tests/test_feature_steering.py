"""Tests for Feature Steering module."""

import pytest
import torch

from speech_sae.models.sparse_autoencoder import SparseAutoencoder
from speech_sae.models.feature_steering import (
    FeatureSteering,
    FeatureSteeringConfig,
    SteeringDirection,
    SteeringHook,
)


class TestFeatureSteering:
    """Test suite for FeatureSteering."""
    
    @pytest.fixture
    def sae(self):
        """Create a SAE for testing."""
        return SparseAutoencoder(input_dim=512, hidden_dim=2048)
    
    @pytest.fixture
    def steering(self, sae):
        """Create a FeatureSteering module for testing."""
        fs = FeatureSteering(sae=sae)
        fs.register_feature_mapping("age", [0, 1, 2, 3, 4])
        fs.register_feature_mapping("gender", [10, 11, 12])
        return fs
    
    def test_init(self):
        """Test initialization."""
        fs = FeatureSteering()
        
        assert fs.sae is None
        assert fs._feature_mappings == {}
    
    def test_init_with_sae(self, sae):
        """Test initialization with SAE."""
        fs = FeatureSteering(sae=sae)
        
        assert fs.sae is sae
    
    def test_register_feature_mapping(self, sae):
        """Test registering feature mappings."""
        fs = FeatureSteering(sae=sae)
        
        fs.register_feature_mapping("age", [0, 1, 2])
        
        assert "age" in fs._feature_mappings
        assert torch.equal(
            fs._feature_mappings["age"]["indices"],
            torch.tensor([0, 1, 2])
        )
    
    def test_register_feature_mapping_with_weights(self, sae):
        """Test registering feature mappings with custom weights."""
        fs = FeatureSteering(sae=sae)
        
        weights = torch.tensor([1.0, 0.5, 0.25])
        fs.register_feature_mapping("age", [0, 1, 2], weights=weights)
        
        assert torch.equal(
            fs._feature_mappings["age"]["weights"],
            weights
        )
    
    def test_compute_steering_vector(self, steering):
        """Test computing steering vector."""
        vector = steering.compute_steering_vector("age")
        
        assert vector.shape == (512,)
        # Should be approximately unit norm (normalized)
        assert abs(vector.norm().item() - 1.0) < 1e-5
    
    def test_compute_steering_vector_suppress(self, steering):
        """Test computing suppression steering vector."""
        amplify = steering.compute_steering_vector("age", SteeringDirection.AMPLIFY)
        suppress = steering.compute_steering_vector("age", SteeringDirection.SUPPRESS)
        
        assert torch.allclose(amplify, -suppress)
    
    def test_compute_steering_vector_no_sae(self):
        """Test that computing steering vector without SAE raises error."""
        fs = FeatureSteering()
        fs.register_feature_mapping("age", [0, 1, 2])
        
        with pytest.raises(ValueError, match="SAE must be set"):
            fs.compute_steering_vector("age")
    
    def test_compute_steering_vector_unknown_feature(self, steering):
        """Test that unknown feature raises error."""
        with pytest.raises(ValueError, match="not registered"):
            steering.compute_steering_vector("unknown")
    
    def test_steer_activations(self, steering):
        """Test steering activations."""
        activations = torch.randn(16, 512)
        
        steered = steering.steer_activations(
            activations,
            feature_type="age",
            strength=1.0,
        )
        
        assert steered.shape == activations.shape
        # Steered should differ from original
        assert not torch.allclose(steered, activations)
    
    def test_steer_activations_zero_strength(self, steering):
        """Test steering with zero strength is identity."""
        activations = torch.randn(16, 512)
        
        steered = steering.steer_activations(
            activations,
            feature_type="age",
            strength=0.0,
        )
        
        assert torch.allclose(steered, activations)
    
    def test_steer_multiple(self, steering):
        """Test applying multiple steering operations."""
        activations = torch.randn(16, 512)
        
        configs = [
            FeatureSteeringConfig(feature_type="age", strength=1.0),
            FeatureSteeringConfig(feature_type="gender", strength=0.5),
        ]
        
        steered = steering.steer_multiple(activations, configs)
        
        assert steered.shape == activations.shape
    
    def test_get_feature_projection(self, steering):
        """Test projecting activations onto feature direction."""
        activations = torch.randn(16, 512)
        
        projection = steering.get_feature_projection(activations, "age")
        
        assert projection.shape == (16,)
    
    def test_forward(self, steering):
        """Test forward pass."""
        activations = torch.randn(16, 512)
        
        steered = steering(
            activations,
            feature_type="age",
            strength=1.0,
        )
        
        assert steered.shape == activations.shape
    
    def test_save_load_feature_mappings(self, steering, tmp_path):
        """Test saving and loading feature mappings."""
        # Compute a steering vector to also save
        steering.compute_steering_vector("age")
        
        save_path = tmp_path / "mappings.pt"
        steering.save_feature_mappings(str(save_path))
        
        # Create new steering and load
        new_steering = FeatureSteering()
        new_steering.load_feature_mappings(str(save_path))
        
        assert "age" in new_steering._feature_mappings
        assert "age" in new_steering._steering_vectors


class TestSteeringHook:
    """Test suite for SteeringHook."""
    
    @pytest.fixture
    def feature_steering(self):
        """Create a FeatureSteering module for testing."""
        sae = SparseAutoencoder(input_dim=512, hidden_dim=2048)
        fs = FeatureSteering(sae=sae)
        fs.register_feature_mapping("age", [0, 1, 2])
        return fs
    
    def test_hook_init(self, feature_steering):
        """Test hook initialization."""
        hook = SteeringHook(
            feature_steering=feature_steering,
            feature_type="age",
            strength=1.0,
        )
        
        assert hook.feature_type == "age"
        assert hook.strength == 1.0
        assert hook.direction == SteeringDirection.AMPLIFY
    
    def test_hook_call_tensor(self, feature_steering):
        """Test hook call with tensor output."""
        hook = SteeringHook(
            feature_steering=feature_steering,
            feature_type="age",
            strength=1.0,
        )
        
        output = torch.randn(16, 512)
        steered = hook(None, None, output)
        
        assert steered.shape == output.shape
    
    def test_hook_call_tuple(self, feature_steering):
        """Test hook call with tuple output."""
        hook = SteeringHook(
            feature_steering=feature_steering,
            feature_type="age",
            strength=1.0,
        )
        
        output = (torch.randn(16, 512), torch.randn(16, 512))
        steered = hook(None, None, output)
        
        assert isinstance(steered, tuple)
        assert len(steered) == 2
        assert steered[0].shape == output[0].shape


class TestFeatureSteeringConfig:
    """Test suite for FeatureSteeringConfig."""
    
    def test_config_defaults(self):
        """Test default config values."""
        config = FeatureSteeringConfig(feature_type="age")
        
        assert config.feature_type == "age"
        assert config.strength == 1.0
        assert config.direction == SteeringDirection.AMPLIFY
        assert config.layer_indices is None
    
    def test_config_custom_values(self):
        """Test custom config values."""
        config = FeatureSteeringConfig(
            feature_type="gender",
            strength=2.0,
            direction=SteeringDirection.SUPPRESS,
            layer_indices=[0, 1, 2],
        )
        
        assert config.feature_type == "gender"
        assert config.strength == 2.0
        assert config.direction == SteeringDirection.SUPPRESS
        assert config.layer_indices == [0, 1, 2]
