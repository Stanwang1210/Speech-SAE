"""Whisper Feature Extractor for ASR interpretability.

This module provides tools to extract intermediate activations from Whisper
models for analysis and interpretability studies.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Union, Any, Callable
from dataclasses import dataclass, field


# Default hidden dimension for whisper-base model
DEFAULT_WHISPER_HIDDEN_DIM = 512


@dataclass
class ExtractionConfig:
    """Configuration for feature extraction.
    
    Attributes:
        model_name: Name of the Whisper model to use.
        layer_indices: List of layer indices to extract features from.
        component: Component to extract ('encoder', 'decoder', or 'both').
        aggregation: How to aggregate features ('mean', 'max', 'none').
    """
    model_name: str = "openai/whisper-base"
    layer_indices: List[int] = field(default_factory=lambda: [-1])
    component: str = "encoder"
    aggregation: str = "mean"


class WhisperFeatureExtractor(nn.Module):
    """Extract intermediate features from Whisper models.
    
    This class hooks into Whisper model layers to extract activations
    for interpretability analysis with Sparse Autoencoders.
    
    Attributes:
        model: The underlying Whisper model.
        config: Extraction configuration.
        hooks: Registered forward hooks.
        activations: Stored activations from hooks.
    """
    
    def __init__(
        self,
        model: Optional[nn.Module] = None,
        config: Optional[ExtractionConfig] = None,
    ):
        """Initialize the Whisper Feature Extractor.
        
        Args:
            model: Pre-loaded Whisper model. If None, will be loaded based on config.
            config: Extraction configuration.
        """
        super().__init__()
        
        self.config = config or ExtractionConfig()
        self._model = model
        self._hooks: List[Any] = []
        self._activations: Dict[str, torch.Tensor] = {}
        
    @property
    def model(self) -> nn.Module:
        """Get the underlying model, loading if necessary."""
        if self._model is None:
            self._model = self._load_model()
        return self._model
    
    def _load_model(self) -> nn.Module:
        """Load the Whisper model.
        
        Returns:
            Loaded Whisper model.
            
        Raises:
            ImportError: If transformers is not installed.
        """
        try:
            from transformers import WhisperModel
            return WhisperModel.from_pretrained(self.config.model_name)
        except ImportError:
            raise ImportError(
                "transformers library is required. Install with: pip install transformers"
            )
    
    def _get_hook_fn(self, name: str) -> Callable:
        """Create a hook function that stores activations.
        
        Args:
            name: Name to store the activation under.
            
        Returns:
            Hook function.
        """
        def hook(module: nn.Module, input: Tuple, output: Any) -> None:
            if isinstance(output, tuple):
                self._activations[name] = output[0].detach()
            else:
                self._activations[name] = output.detach()
        return hook
    
    def register_hooks(self) -> None:
        """Register forward hooks on specified layers."""
        self.remove_hooks()  # Clear any existing hooks
        
        encoder = self.model.encoder
        decoder = self.model.decoder if hasattr(self.model, 'decoder') else None
        
        for layer_idx in self.config.layer_indices:
            if self.config.component in ("encoder", "both"):
                if hasattr(encoder, 'layers'):
                    layer = encoder.layers[layer_idx]
                    hook = layer.register_forward_hook(
                        self._get_hook_fn(f"encoder_layer_{layer_idx}")
                    )
                    self._hooks.append(hook)
            
            if self.config.component in ("decoder", "both") and decoder is not None:
                if hasattr(decoder, 'layers'):
                    layer = decoder.layers[layer_idx]
                    hook = layer.register_forward_hook(
                        self._get_hook_fn(f"decoder_layer_{layer_idx}")
                    )
                    self._hooks.append(hook)
    
    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._activations = {}
    
    def extract_features(
        self,
        input_features: torch.Tensor,
        decoder_input_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract features from the specified layers.
        
        Args:
            input_features: Mel spectrogram features of shape (batch, n_mels, time).
            decoder_input_ids: Optional decoder input IDs for full model forward.
            
        Returns:
            Dictionary mapping layer names to their activations.
        """
        self._activations = {}
        
        # Ensure hooks are registered
        if not self._hooks:
            self.register_hooks()
        
        # Forward pass
        with torch.no_grad():
            if decoder_input_ids is not None and hasattr(self.model, 'decoder'):
                _ = self.model(input_features, decoder_input_ids=decoder_input_ids)
            else:
                _ = self.model.encoder(input_features)
        
        # Apply aggregation
        aggregated = {}
        for name, activation in self._activations.items():
            if self.config.aggregation == "mean":
                aggregated[name] = activation.mean(dim=1)  # Average over time
            elif self.config.aggregation == "max":
                aggregated[name] = activation.max(dim=1)[0]
            else:
                aggregated[name] = activation
        
        return aggregated
    
    def get_layer_output_dim(self) -> int:
        """Get the output dimension of the model layers.
        
        Returns:
            Hidden dimension of the model.
        """
        if hasattr(self.model, 'config'):
            return self.model.config.d_model
        # Fallback for different model versions
        return DEFAULT_WHISPER_HIDDEN_DIM
    
    def forward(
        self,
        input_features: torch.Tensor,
        decoder_input_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass that extracts and returns features.
        
        Args:
            input_features: Mel spectrogram features.
            decoder_input_ids: Optional decoder input IDs.
            
        Returns:
            Dictionary of extracted features.
        """
        return self.extract_features(input_features, decoder_input_ids)
    
    def __del__(self):
        """Clean up hooks on deletion."""
        self.remove_hooks()


def create_feature_extractor(
    model_name: str = "openai/whisper-base",
    layer_indices: Optional[List[int]] = None,
    component: str = "encoder",
    aggregation: str = "mean",
) -> WhisperFeatureExtractor:
    """Factory function to create a WhisperFeatureExtractor.
    
    Args:
        model_name: Name of the Whisper model.
        layer_indices: Layer indices to extract from.
        component: Model component ('encoder', 'decoder', 'both').
        aggregation: Aggregation method ('mean', 'max', 'none').
        
    Returns:
        Configured WhisperFeatureExtractor instance.
    """
    config = ExtractionConfig(
        model_name=model_name,
        layer_indices=layer_indices or [-1],
        component=component,
        aggregation=aggregation,
    )
    return WhisperFeatureExtractor(config=config)
