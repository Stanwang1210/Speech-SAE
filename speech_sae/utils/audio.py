"""Audio utility functions for Speech-SAE.

This module provides common audio loading and preprocessing functions
for working with speech data.
"""

from typing import Optional, Tuple, Union, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    import numpy as np


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
    mono: bool = True,
) -> Tuple["np.ndarray", int]:
    """Load audio file and optionally resample.
    
    Args:
        path: Path to audio file.
        target_sr: Target sample rate.
        mono: Whether to convert to mono.
        
    Returns:
        Tuple of (audio_array, sample_rate).
        
    Raises:
        ImportError: If required libraries are not installed.
        FileNotFoundError: If audio file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    
    try:
        import librosa
        audio, sr = librosa.load(str(path), sr=target_sr, mono=mono)
        return audio, sr
    except ImportError:
        raise ImportError(
            "librosa is required for audio loading. Install with: pip install librosa"
        )


def preprocess_audio(
    audio,
    sample_rate: int = 16000,
    normalize: bool = True,
    trim_silence: bool = False,
    trim_db: float = 20.0,
):
    """Preprocess audio for model input.
    
    Args:
        audio: Audio array.
        sample_rate: Sample rate of the audio.
        normalize: Whether to normalize audio amplitude.
        trim_silence: Whether to trim leading/trailing silence.
        trim_db: Threshold in dB for silence trimming.
        
    Returns:
        Preprocessed audio array.
    """
    try:
        import numpy as np
    except ImportError:
        raise ImportError(
            "numpy is required. Install with: pip install numpy"
        )
    
    audio = np.array(audio)
    
    # Normalize
    if normalize:
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val
    
    # Trim silence
    if trim_silence:
        try:
            import librosa
            audio, _ = librosa.effects.trim(audio, top_db=trim_db)
        except ImportError:
            pass  # Skip trimming if librosa not available
    
    return audio


def resample_audio(
    audio,
    orig_sr: int,
    target_sr: int,
):
    """Resample audio to target sample rate.
    
    Args:
        audio: Audio array.
        orig_sr: Original sample rate.
        target_sr: Target sample rate.
        
    Returns:
        Resampled audio array.
    """
    if orig_sr == target_sr:
        return audio
    
    try:
        import librosa
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    except ImportError:
        raise ImportError(
            "librosa is required for resampling. Install with: pip install librosa"
        )


def compute_mel_spectrogram(
    audio,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
):
    """Compute mel spectrogram from audio.
    
    Args:
        audio: Audio array.
        sample_rate: Sample rate of audio.
        n_mels: Number of mel bands.
        n_fft: FFT window size.
        hop_length: Hop length between frames.
        
    Returns:
        Mel spectrogram array.
    """
    try:
        import librosa
        import numpy as np
        
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        
        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        return log_mel_spec
    except ImportError:
        raise ImportError(
            "librosa is required for mel spectrogram computation. "
            "Install with: pip install librosa"
        )


def get_audio_duration(
    path: Union[str, Path],
) -> float:
    """Get duration of audio file in seconds.
    
    Args:
        path: Path to audio file.
        
    Returns:
        Duration in seconds.
    """
    try:
        import librosa
        return librosa.get_duration(path=str(path))
    except ImportError:
        raise ImportError(
            "librosa is required. Install with: pip install librosa"
        )


def split_audio(
    audio,
    sample_rate: int,
    chunk_duration: float = 30.0,
    overlap: float = 0.0,
):
    """Split audio into chunks.
    
    Args:
        audio: Audio array.
        sample_rate: Sample rate.
        chunk_duration: Duration of each chunk in seconds.
        overlap: Overlap between chunks in seconds.
        
    Returns:
        List of audio chunks.
    """
    try:
        import numpy as np
    except ImportError:
        raise ImportError("numpy is required")
    
    chunk_samples = int(chunk_duration * sample_rate)
    overlap_samples = int(overlap * sample_rate)
    step = chunk_samples - overlap_samples
    
    chunks = []
    start = 0
    while start < len(audio):
        end = start + chunk_samples
        chunk = audio[start:end]
        
        # Pad last chunk if necessary
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        
        chunks.append(chunk)
        start += step
    
    return chunks
