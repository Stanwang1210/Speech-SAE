"""Feature Steering module for manipulating ASR model behavior.

This module provides tools to steer speech features (age, gender, emotion, accent)
by modifying activations in the ASR model using learned SAE features.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass
from enum import Enum


class SteeringDirection(Enum):
    """Direction of feature steering."""
    AMPLIFY = "amplify"
    SUPPRESS = "suppress"
    NEUTRAL = "neutral"


@dataclass
class FeatureSteeringConfig:
    """Configuration for feature steering.
    
    Attributes:
        feature_type: Type of feature to steer (e.g., 'age', 'gender', 'emotion', 'accent').
        strength: Steering strength multiplier.
        direction: Direction of steering.
        layer_indices: Layers to apply steering to.
    """
    feature_type: str
    strength: float = 1.0
    direction: SteeringDirection = SteeringDirection.AMPLIFY
    layer_indices: Optional[List[int]] = None


class FeatureSteering(nn.Module):
    """Feature Steering for modifying ASR model behavior.
    
    Uses learned SAE features to steer speech characteristics in the model's
    internal representations.
    
    Attributes:
        sae: The Sparse Autoencoder for feature extraction.
        feature_directions: Learned steering directions for each feature type.
        config: Steering configuration.
    """
    
    def __init__(
        self,
        sae: Optional[nn.Module] = None,
        feature_mappings: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        """Initialize the Feature Steering module.
        
        Args:
            sae: Pre-trained Sparse Autoencoder.
            feature_mappings: Dictionary mapping feature types to dicts containing
                'indices' and 'weights' tensors.
        """
        super().__init__()
        
        self.sae = sae
        self._feature_mappings: Dict[str, Dict[str, torch.Tensor]] = feature_mappings or {}
        self._steering_vectors: Dict[str, torch.Tensor] = {}
    
    def register_feature_mapping(
        self,
        feature_type: str,
        sae_indices: Union[List[int], torch.Tensor],
        weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Register a mapping from feature type to SAE indices.
        
        Args:
            feature_type: Name of the feature (e.g., 'age', 'gender').
            sae_indices: Indices of SAE features associated with this feature.
            weights: Optional weights for each SAE feature.
        """
        if isinstance(sae_indices, list):
            sae_indices = torch.tensor(sae_indices)
        
        self._feature_mappings[feature_type] = {
            "indices": sae_indices,
            "weights": weights if weights is not None else torch.ones_like(sae_indices, dtype=torch.float),
        }
    
    def compute_steering_vector(
        self,
        feature_type: str,
        direction: SteeringDirection = SteeringDirection.AMPLIFY,
    ) -> torch.Tensor:
        """Compute steering vector for a feature type.
        
        Args:
            feature_type: Name of the feature to steer.
            direction: Direction of steering.
            
        Returns:
            Steering vector in input space.
            
        Raises:
            ValueError: If feature type is not registered or SAE is not set.
        """
        if feature_type not in self._feature_mappings:
            raise ValueError(f"Feature type '{feature_type}' not registered")
        
        if self.sae is None:
            raise ValueError("SAE must be set to compute steering vectors")
        
        mapping = self._feature_mappings[feature_type]
        indices = mapping["indices"]
        weights = mapping["weights"]
        
        # Get decoder directions from SAE
        decoder_directions = self.sae.get_decoder_directions()
        
        # Compute weighted sum of relevant decoder directions
        steering_vector = torch.zeros(decoder_directions.shape[1])
        for idx, weight in zip(indices, weights):
            steering_vector += weight * decoder_directions[idx]
        
        # Normalize
        steering_vector = steering_vector / (steering_vector.norm() + 1e-8)
        
        # Apply direction
        if direction == SteeringDirection.SUPPRESS:
            steering_vector = -steering_vector
        elif direction == SteeringDirection.NEUTRAL:
            steering_vector = torch.zeros_like(steering_vector)
        
        self._steering_vectors[feature_type] = steering_vector
        return steering_vector
    
    def steer_activations(
        self,
        activations: torch.Tensor,
        feature_type: str,
        strength: float = 1.0,
        direction: SteeringDirection = SteeringDirection.AMPLIFY,
    ) -> torch.Tensor:
        """Apply steering to activations.
        
        Args:
            activations: Input activations to steer.
            feature_type: Feature type to steer.
            strength: Steering strength multiplier.
            direction: Direction of steering.
            
        Returns:
            Steered activations.
        """
        # Get or compute steering vector
        if feature_type not in self._steering_vectors:
            steering_vector = self.compute_steering_vector(feature_type, direction)
        else:
            steering_vector = self._steering_vectors[feature_type]
        
        # Move to same device as activations
        steering_vector = steering_vector.to(activations.device)
        
        # Apply steering
        steered = activations + strength * steering_vector
        
        return steered
    
    def steer_multiple(
        self,
        activations: torch.Tensor,
        configs: List[FeatureSteeringConfig],
    ) -> torch.Tensor:
        """Apply multiple steering operations.
        
        Args:
            activations: Input activations to steer.
            configs: List of steering configurations to apply.
            
        Returns:
            Steered activations after all operations.
        """
        steered = activations
        for config in configs:
            steered = self.steer_activations(
                steered,
                feature_type=config.feature_type,
                strength=config.strength,
                direction=config.direction,
            )
        return steered
    
    def get_feature_projection(
        self,
        activations: torch.Tensor,
        feature_type: str,
    ) -> torch.Tensor:
        """Project activations onto feature direction.
        
        Args:
            activations: Input activations.
            feature_type: Feature type to project onto.
            
        Returns:
            Scalar projection values.
        """
        if feature_type not in self._steering_vectors:
            self.compute_steering_vector(feature_type)
        
        steering_vector = self._steering_vectors[feature_type].to(activations.device)
        
        # Compute dot product
        projection = torch.einsum('...d,d->...', activations, steering_vector)
        
        return projection
    
    def forward(
        self,
        activations: torch.Tensor,
        feature_type: str,
        strength: float = 1.0,
        direction: SteeringDirection = SteeringDirection.AMPLIFY,
    ) -> torch.Tensor:
        """Forward pass applies steering.
        
        Args:
            activations: Input activations.
            feature_type: Feature to steer.
            strength: Steering strength.
            direction: Steering direction.
            
        Returns:
            Steered activations.
        """
        return self.steer_activations(activations, feature_type, strength, direction)
    
    def save_feature_mappings(self, path: str) -> None:
        """Save feature mappings to file.
        
        Args:
            path: Path to save mappings.
        """
        torch.save({
            "feature_mappings": self._feature_mappings,
            "steering_vectors": self._steering_vectors,
        }, path)
    
    def load_feature_mappings(self, path: str, map_location: Optional[str] = None) -> None:
        """Load feature mappings from file.
        
        Args:
            path: Path to load mappings from.
            map_location: Device mapping location.
        """
        data = torch.load(path, map_location=map_location)
        self._feature_mappings = data.get("feature_mappings", {})
        self._steering_vectors = data.get("steering_vectors", {})


class SteeringHook:
    """Hook for applying steering during model forward pass."""
    
    def __init__(
        self,
        feature_steering: FeatureSteering,
        feature_type: str,
        strength: float = 1.0,
        direction: SteeringDirection = SteeringDirection.AMPLIFY,
    ):
        """Initialize the steering hook.
        
        Args:
            feature_steering: FeatureSteering module to use.
            feature_type: Feature type to steer.
            strength: Steering strength.
            direction: Steering direction.
        """
        self.feature_steering = feature_steering
        self.feature_type = feature_type
        self.strength = strength
        self.direction = direction
    
    def __call__(
        self,
        module: nn.Module,
        input: Tuple,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Apply steering to module output.
        
        Args:
            module: The module being hooked.
            input: Module inputs.
            output: Module output to steer.
            
        Returns:
            Steered output.
        """
        if isinstance(output, tuple):
            steered = self.feature_steering.steer_activations(
                output[0],
                self.feature_type,
                self.strength,
                self.direction,
            )
            return (steered,) + output[1:]
        return self.feature_steering.steer_activations(
            output,
            self.feature_type,
            self.strength,
            self.direction,
        )
