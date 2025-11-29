"""
Audio loading utilities.
"""

import librosa
import numpy as np
from pathlib import Path
from typing import Tuple


def load_audio(file_path: str) -> Tuple[np.ndarray, float]:
    """
    Load audio file and return waveform and sample rate.
    
    Args:
        file_path: Path to audio file
        
    Returns:
        Tuple of (waveform, sample_rate)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is not supported or audio is silent
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    if not path.suffix.lower() in ['.wav', '.mp3', '.flac', '.m4a']:
        raise ValueError(f"Unsupported audio format: {path.suffix}")
    
    try:
        waveform, sample_rate = librosa.load(str(path), sr=None, mono=True)
    except Exception as e:
        raise ValueError(f"Failed to load audio file: {str(e)}")
    
    if len(waveform) == 0 or np.max(np.abs(waveform)) < 1e-6:
        raise ValueError("Audio file appears to be silent or empty")
    
    return waveform, sample_rate

