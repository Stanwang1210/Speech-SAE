# Speech-SAE

Interpretability tools for ASR systems using Sparse Autoencoders.

## Overview

This project focuses on the interpretability of Automatic Speech Recognition (ASR) systems, particularly Whisper. We aim to:

1. **Localize speech features** such as age, gender, emotion, and accent in ASR system activations
2. **Use Sparse Autoencoders (SAE)** for mechanistic interpretability
3. **Steer those features** to modify model behavior

## Features

- **Sparse Autoencoder**: Train and use SAEs to extract interpretable features from Whisper activations
- **Whisper Feature Extraction**: Hook into Whisper model layers to extract intermediate representations
- **Feature Steering**: Modify model behavior by steering learned feature directions
- **Common Voice Integration**: Load and process Mozilla Common Voice dataset
- **VoxProfile Labeling**: Automatically infer age, gender, emotion, and accent labels when not available

## Installation

```bash
# Basic installation
pip install -e .

# Full installation with all dependencies
pip install -e ".[full]"

# Development installation
pip install -e ".[dev]"
```

## Quick Start

### 1. Training a Sparse Autoencoder

```python
import torch
from speech_sae.models import SparseAutoencoder

# Create SAE
sae = SparseAutoencoder(
    input_dim=512,  # Whisper hidden dimension
    hidden_dim=2048,  # Overcomplete representation
    sparsity_coef=1e-3,
)

# Training loop
optimizer = torch.optim.Adam(sae.parameters(), lr=1e-4)
for batch in dataloader:
    reconstructed, encoded = sae(batch)
    losses = sae.compute_loss(batch, reconstructed, encoded)
    
    optimizer.zero_grad()
    losses["total_loss"].backward()
    optimizer.step()

# Save model
sae.save("checkpoints/sae.pt")
```

### 2. Extracting Features from Whisper

```python
from speech_sae.models import WhisperFeatureExtractor, create_feature_extractor

# Create feature extractor
extractor = create_feature_extractor(
    model_name="openai/whisper-base",
    layer_indices=[-1, -2, -3],  # Last 3 layers
    component="encoder",
    aggregation="mean",
)

# Extract features
features = extractor.extract_features(input_features)
```

### 3. Feature Steering

```python
from speech_sae.models import FeatureSteering, SteeringDirection

# Create steering module
steering = FeatureSteering(sae=sae)

# Register feature mappings (from SAE analysis)
steering.register_feature_mapping("age", [0, 1, 2, 3, 4])
steering.register_feature_mapping("gender", [10, 11, 12])

# Steer activations
steered = steering.steer_activations(
    activations,
    feature_type="age",
    strength=1.5,
    direction=SteeringDirection.AMPLIFY,
)
```

### 4. Loading Common Voice Dataset

```python
from speech_sae.data import CommonVoiceDataset, load_common_voice

# Load dataset
dataset = load_common_voice(
    language="en",
    split="train",
    max_samples=1000,
)

# Get a sample
sample = dataset[0]
print(f"Text: {sample['text']}")
print(f"Age: {sample['age']}")
print(f"Gender: {sample['gender']}")
```

### 5. Using VoxProfile for Label Inference

```python
from speech_sae.data import VoxProfileLabeler, create_labeler

# Create labeler
labeler = create_labeler(
    features=["age", "gender", "emotion", "accent"],
    device="cuda",
)

# Infer labels for audio features
labels = labeler.infer_single(audio_features)
print(f"Predicted age: {labels.age} (confidence: {labels.confidence['age']:.2f})")
print(f"Predicted gender: {labels.gender}")
```

## Project Structure

```
speech_sae/
├── models/
│   ├── sparse_autoencoder.py  # SAE implementation
│   ├── whisper_extractor.py   # Whisper feature extraction
│   └── feature_steering.py    # Feature steering module
├── data/
│   ├── common_voice.py        # Common Voice dataset loader
│   └── voxprofile.py          # VoxProfile label inference
└── utils/
    ├── audio.py               # Audio processing utilities
    └── config.py              # Configuration management
```

## Configuration

Default configuration is in `configs/default.json`. Key settings:

```json
{
  "model": {
    "whisper": {
      "name": "openai/whisper-base",
      "layer_indices": [-1, -2, -3]
    },
    "sae": {
      "hidden_dim": 2048,
      "sparsity_coef": 0.001
    }
  },
  "data": {
    "common_voice": {
      "language": "en",
      "sample_rate": 16000
    }
  }
}
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=speech_sae

# Run specific test file
pytest tests/test_sparse_autoencoder.py
```

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0
- NumPy >= 1.21.0

Optional (for full functionality):
- transformers >= 4.20.0 (for Whisper models)
- datasets >= 2.0.0 (for Common Voice)
- librosa >= 0.9.0 (for audio processing)

## License

MIT License
