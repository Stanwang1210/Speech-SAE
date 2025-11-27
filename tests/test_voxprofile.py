"""Tests for VoxProfile labeler."""

import pytest
import torch

from speech_sae.data.voxprofile import (
    VoxProfileLabeler,
    VoxProfileConfig,
    FeatureType,
    InferredLabels,
    create_labeler,
)


class TestInferredLabels:
    """Test suite for InferredLabels."""
    
    def test_init_defaults(self):
        """Test default initialization."""
        labels = InferredLabels()
        
        assert labels.age is None
        assert labels.gender is None
        assert labels.emotion is None
        assert labels.accent is None
        assert labels.confidence == {}
    
    def test_init_with_values(self):
        """Test initialization with values."""
        labels = InferredLabels(
            age="adult",
            gender="female",
            emotion="happy",
            accent="british",
            confidence={"age": 0.9, "gender": 0.95},
        )
        
        assert labels.age == "adult"
        assert labels.gender == "female"
        assert labels.emotion == "happy"
        assert labels.accent == "british"
        assert labels.confidence["age"] == 0.9
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        labels = InferredLabels(age="adult", gender="male")
        
        d = labels.to_dict()
        
        assert d["age"] == "adult"
        assert d["gender"] == "male"
        assert d["emotion"] is None
        assert d["accent"] is None


class TestVoxProfileConfig:
    """Test suite for VoxProfileConfig."""
    
    def test_defaults(self):
        """Test default configuration."""
        config = VoxProfileConfig()
        
        assert config.model_path is None
        assert config.device == "cpu"
        assert config.batch_size == 16
        assert len(config.features_to_infer) == 4
    
    def test_custom_features(self):
        """Test custom feature selection."""
        config = VoxProfileConfig(
            features_to_infer=[FeatureType.AGE, FeatureType.GENDER]
        )
        
        assert len(config.features_to_infer) == 2
        assert FeatureType.AGE in config.features_to_infer
        assert FeatureType.GENDER in config.features_to_infer


class TestVoxProfileLabeler:
    """Test suite for VoxProfileLabeler."""
    
    @pytest.fixture
    def labeler(self):
        """Create a labeler for testing."""
        return VoxProfileLabeler()
    
    def test_init_defaults(self, labeler):
        """Test default initialization."""
        assert labeler.config is not None
        assert not labeler._loaded
        assert labeler._models == {}
    
    def test_label_maps(self, labeler):
        """Test label mappings are defined."""
        assert len(labeler.GENDER_LABELS) > 0
        assert len(labeler.AGE_LABELS) > 0
        assert len(labeler.EMOTION_LABELS) > 0
        assert len(labeler.ACCENT_LABELS) > 0
    
    def test_load_models(self, labeler):
        """Test model loading."""
        labeler.load_models()
        
        assert labeler._loaded
        assert len(labeler._models) == len(labeler.config.features_to_infer)
    
    def test_infer_single(self, labeler):
        """Test inferring labels for a single sample."""
        # Create dummy features (768-dim as expected by classifier)
        features = torch.randn(768)
        
        labels = labeler.infer_single(features)
        
        assert labels.age is not None
        assert labels.gender is not None
        assert labels.emotion is not None
        assert labels.accent is not None
        assert len(labels.confidence) == 4
    
    def test_infer_single_batched_input(self, labeler):
        """Test inferring labels with batched input (batch_size=1)."""
        features = torch.randn(1, 768)
        
        labels = labeler.infer_single(features)
        
        assert labels.age is not None
    
    def test_infer_batch(self, labeler):
        """Test inferring labels for a batch."""
        features = torch.randn(8, 768)
        
        results = labeler.infer_batch(features)
        
        assert len(results) == 8
        for labels in results:
            assert isinstance(labels, InferredLabels)
            assert labels.age is not None
    
    def test_get_confidence_threshold(self, labeler):
        """Test getting confidence thresholds."""
        thresholds = labeler.get_confidence_threshold(0.8)
        
        assert len(thresholds) == 4
        for ft in labeler.config.features_to_infer:
            assert thresholds[ft] == 0.8
    
    def test_filter_by_confidence(self, labeler):
        """Test filtering by confidence."""
        labels = InferredLabels(
            age="adult",
            gender="male",
            confidence={"age": 0.9, "gender": 0.5}
        )
        
        filtered = labeler.filter_by_confidence(labels, threshold=0.7)
        
        assert filtered.age == "adult"
        assert filtered.gender is None  # Below threshold


class TestCreateLabeler:
    """Test suite for create_labeler factory function."""
    
    def test_create_default(self):
        """Test creating labeler with defaults."""
        labeler = create_labeler()
        
        assert labeler.config.device == "cpu"
        assert len(labeler.config.features_to_infer) == 4
    
    def test_create_with_features(self):
        """Test creating labeler with specific features."""
        labeler = create_labeler(features=["age", "gender"])
        
        assert len(labeler.config.features_to_infer) == 2
    
    def test_create_with_device(self):
        """Test creating labeler with specific device."""
        labeler = create_labeler(device="cpu")
        
        assert labeler.config.device == "cpu"
