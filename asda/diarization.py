"""
Speaker diarization module supporting both pyannote.audio and WhisperX.
"""

import os
import numpy as np
from typing import List, Dict, Optional
import torch
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Fix for PyTorch 2.6+ compatibility with WhisperX dependencies
# Add omegaconf classes to safe globals before any imports that might use it
try:
    from omegaconf import ListConfig, ContainerMetadata
    try:
        # Add all omegaconf classes that might be in model files
        torch.serialization.add_safe_globals([ListConfig, ContainerMetadata])
    except (AttributeError, TypeError, ValueError):
        # Already added or not supported in this PyTorch version
        pass
except ImportError:
    try:
        # Try importing individually if combined import fails
        from omegaconf import ListConfig
        try:
            torch.serialization.add_safe_globals([ListConfig])
        except (AttributeError, TypeError, ValueError):
            pass
    except ImportError:
        pass
    try:
        from omegaconf.base import ContainerMetadata
        try:
            torch.serialization.add_safe_globals([ContainerMetadata])
        except (AttributeError, TypeError, ValueError):
            pass
    except ImportError:
        pass


class SpeakerDiarizer:
    """
    Handles speaker diarization using pyannote.audio or WhisperX.
    """
    
    def __init__(self, method: str = "auto", auth_token: str = None):
        """
        Initialize the diarization pipeline.
        
        Args:
            method: Diarization method - "pyannote", "whisperx", or "auto" (default: auto)
            auth_token: HuggingFace token for pyannote models (optional)
        """
        self.method = method
        self.auth_token = auth_token
        self.pyannote_pipeline = None
        self.whisperx_model = None
        self.whisperx_diarize_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def _load_pyannote(self):
        """Load the pyannote diarization pipeline."""
        if self.pyannote_pipeline is None:
            from pyannote.audio import Pipeline
            import pyannote.audio
            
            token = self.auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
            
            if not token:
                raise RuntimeError(
                    "HuggingFace token required for pyannote method.\n\n"
                    "Provide it via: --hf-token YOUR_TOKEN or set HF_TOKEN environment variable\n\n"
                    "Alternatively, use --method whisperx to use WhisperX (no HuggingFace required)"
                )
            
            # Check pyannote.audio version to use correct API
            pyannote_version = getattr(pyannote.audio, "__version__", "0.0.0")
            is_v4 = pyannote_version.startswith("4.")
            
            # Suppress warnings temporarily to catch actual errors
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if is_v4:
                        # pyannote.audio 4.x uses 'token' parameter
                        self.pyannote_pipeline = Pipeline.from_pretrained(
                            "pyannote/speaker-diarization-3.1",
                            token=token
                        )
                    else:
                        # pyannote.audio 3.x uses 'use_auth_token' parameter
                        self.pyannote_pipeline = Pipeline.from_pretrained(
                            "pyannote/speaker-diarization-3.1",
                            use_auth_token=token
                        )
                except Exception as load_error:
                    error_msg = str(load_error)
                    if "Could not download" in error_msg or "gated" in error_msg.lower() or "403" in error_msg:
                        raise RuntimeError(
                            "Failed to load pyannote pipeline. This usually means:\n"
                            "1. The token is invalid or expired\n"
                            "2. You haven't accepted the model terms at:\n"
                            "   - https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                            "   - https://huggingface.co/pyannote/segmentation-3.0\n"
                            "   - https://huggingface.co/pyannote/embedding\n\n"
                            "Visit the links above to accept the terms, then try again.\n\n"
                            "Alternatively, use --method whisperx to use WhisperX (no HuggingFace required)"
                        )
                    raise RuntimeError(f"Failed to load pyannote pipeline: {error_msg}")
            
            # Check if pipeline is None (some versions return None instead of raising)
            if self.pyannote_pipeline is None:
                raise RuntimeError(
                    "Pipeline failed to load (returned None). This usually means:\n"
                    "1. The token is invalid or expired\n"
                    "2. You haven't accepted the model terms at:\n"
                    "   - https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                    "   - https://huggingface.co/pyannote/segmentation-3.0\n"
                    "   - https://huggingface.co/pyannote/embedding\n\n"
                    "Visit the links above to accept the terms, then try again.\n\n"
                    "Alternatively, use --method whisperx to use WhisperX (no HuggingFace required)"
                )
            
            if torch.cuda.is_available():
                self.pyannote_pipeline.to(torch.device("cuda"))
    
    def _load_whisperx(self):
        """Load WhisperX models for diarization."""
        if self.whisperx_model is None or self.whisperx_diarize_model is None:
            try:
                import whisperx
                
                # Ensure all omegaconf classes are in safe globals before loading
                try:
                    from omegaconf import ListConfig
                    from omegaconf.base import ContainerMetadata
                    torch.serialization.add_safe_globals([ListConfig, ContainerMetadata])
                except (ImportError, AttributeError, TypeError, ValueError):
                    pass
                
                model_name = "large-v2"
                compute_type = "float16" if self.device == "cuda" else "int8"
                
                # Use faster-whisper directly to avoid TranscriptionOptions issues in WhisperX
                from faster_whisper import WhisperModel
                self.whisperx_model = WhisperModel(model_name, device=self.device, compute_type=compute_type)
                
                # WhisperX's DiarizationPipeline requires pyannote which needs HuggingFace token
                token = self.auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
                
                if not token:
                    raise RuntimeError(
                        "WhisperX diarization requires a HuggingFace token.\n\n"
                        "WhisperX uses pyannote internally for diarization, which requires:\n"
                        "1. Accepting model terms at:\n"
                        "   - https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                        "   - https://huggingface.co/pyannote/segmentation-3.0\n"
                        "   - https://huggingface.co/pyannote/embedding\n"
                        "2. Creating a token at https://huggingface.co/settings/tokens\n"
                        "3. Providing it via: --hf-token YOUR_TOKEN or set HF_TOKEN\n\n"
                        "Alternatively, use --method pyannote with your token"
                    )
                
                # Load diarization pipeline with token
                try:
                    self.whisperx_diarize_model = whisperx.DiarizationPipeline(
                        use_auth_token=token, 
                        device=self.device
                    )
                    if self.whisperx_diarize_model is None:
                        raise RuntimeError("DiarizationPipeline returned None - check token and model access")
                except Exception as diarize_error:
                    error_msg = str(diarize_error)
                    # Check for authentication/model access issues first
                    if "Could not download" in error_msg or "gated" in error_msg.lower() or "403" in error_msg or "private" in error_msg.lower():
                        raise RuntimeError(
                            f"Failed to load WhisperX diarization pipeline: {error_msg}\n\n"
                            "This means you need to:\n"
                            "1. Accept the model terms at these links:\n"
                            "   - https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                            "   - https://huggingface.co/pyannote/segmentation-3.0\n"
                            "   - https://huggingface.co/pyannote/embedding\n"
                            "2. Make sure your HF_TOKEN in .env is valid\n"
                            "3. After accepting terms, try again\n\n"
                            "Visit the links above to accept the terms, then try again."
                        )
                    # Check for NoneType errors (usually means pipeline failed to load)
                    if "NoneType" in error_msg or ("has no attribute" in error_msg and "to" in error_msg):
                        raise RuntimeError(
                            f"Failed to load WhisperX diarization pipeline: {error_msg}\n\n"
                            "This usually means:\n"
                            "1. The token is invalid or expired\n"
                            "2. You haven't accepted the model terms at:\n"
                            "   - https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                            "   - https://huggingface.co/pyannote/segmentation-3.0\n"
                            "   - https://huggingface.co/pyannote/embedding\n\n"
                            "Visit the links above to accept the terms, then try again.\n\n"
                            "If you've already accepted the terms, the issue might be a version compatibility problem.\n"
                            "Try: pip install 'whisperx==3.1.1' 'pyannote.audio==3.1.1'"
                        )
                    # Other errors
                    raise RuntimeError(
                        f"Failed to load WhisperX diarization pipeline: {error_msg}\n\n"
                        "This might be a version compatibility issue. Try:\n"
                        "  pip install 'whisperx==3.1.1' 'pyannote.audio==3.1.1' 'torch==2.5.1' 'torchaudio==2.5.1' 'numpy<2.0'"
                    )
            except ImportError:
                raise RuntimeError(
                    "WhisperX not installed. Install it with: pip install whisperx\n"
                    "Or use pyannote method with --method pyannote"
                )
            except Exception as e:
                error_msg = str(e)
                if "AudioMetaData" in error_msg or "has no attribute" in error_msg:
                    raise RuntimeError(
                        f"TorchAudio compatibility issue: {error_msg}\n\n"
                        "This is a version mismatch between WhisperX and torchaudio.\n"
                        "Solution: Downgrade torchaudio to a compatible version:\n"
                        "  pip install 'torchaudio==2.5.1'\n\n"
                        "Or try using pyannote method instead: --method pyannote"
                    )
                if "weights_only" in error_msg or "WeightsUnpickler" in error_msg or "ContainerMetadata" in error_msg or "ListConfig" in error_msg:
                    # Try to add the missing class and retry once
                    try:
                        from omegaconf.base import ContainerMetadata
                        torch.serialization.add_safe_globals([ContainerMetadata])
                        # Retry loading
                        model_name = "large-v2"
                        compute_type = "float16" if self.device == "cuda" else "int8"
                        self.whisperx_model = whisperx.load_model(model_name, self.device, compute_type=compute_type)
                        self.whisperx_diarize_model = whisperx.DiarizationPipeline(use_auth_token=False, device=self.device)
                        return
                    except Exception:
                        raise RuntimeError(
                            f"PyTorch compatibility issue detected.\n\n"
                            "This is a known issue with PyTorch 2.6+ and WhisperX dependencies.\n"
                            "Quick fix: Downgrade PyTorch:\n"
                            "  pip install 'torch<2.6' 'torchaudio<2.6'\n\n"
                            f"Original error: {error_msg[:200]}..."
                        )
                raise RuntimeError(f"Failed to load WhisperX models: {str(e)}")
    
    def _diarize_pyannote(self, audio_path: str) -> List[Dict]:
        """Perform diarization using pyannote."""
        if self.pyannote_pipeline is None:
            print("  [Step 1/2] Loading pyannote pipeline...")
            self._load_pyannote()
            print("  [Step 1/2] Pipeline loaded")
        
        if self.pyannote_pipeline is None:
            raise RuntimeError("Pyannote pipeline is None. Failed to load pipeline.")
        
        print("  [Step 2/2] Running diarization (this may take several minutes for long files)...")
        diarization = self.pyannote_pipeline(audio_path)
        
        segments = []
        segment_count = 0
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segment_count += 1
            if segment_count % 50 == 0:
                print(f"            Processed {segment_count} segments (current time: {turn.end:.1f}s)...")
            segments.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker
            })
        
        print(f"  [Step 2/2] Diarization complete: {segment_count} segments found")
        return segments
    
    def _diarize_whisperx(self, audio_path: str) -> List[Dict]:
        """Perform diarization using WhisperX."""
        if self.whisperx_model is None or self.whisperx_diarize_model is None:
            print("  [Step 1/4] Loading WhisperX models...")
            self._load_whisperx()
            print("  [Step 1/4] Models loaded successfully")
        
        import whisperx
        
        print("  [Step 2/4] Loading audio file...")
        audio = whisperx.load_audio(audio_path)
        audio_duration = len(audio) / 16000  # WhisperX uses 16kHz
        print(f"  [Step 2/4] Audio loaded: {audio_duration:.2f} seconds")
        
        print("  [Step 3/4] Transcribing audio (this may take several minutes for long files)...")
        print("            Processing in batches - please wait...")
        # Use faster-whisper's transcribe API directly
        # faster-whisper returns segments, text, language
        segments_gen, info = self.whisperx_model.transcribe(
            audio,
            beam_size=5,
            language=None,  # Auto-detect
            task="transcribe",
            word_timestamps=True
        )
        
        # Convert faster-whisper segments to WhisperX format
        segments_list = []
        segment_count = 0
        for segment in segments_gen:
            segment_count += 1
            if segment_count % 10 == 0:
                print(f"            Processed {segment_count} segments (current time: {segment.end:.1f}s)...")
            segment_dict = {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "words": []
            }
            if hasattr(segment, 'words') and segment.words:
                for word in segment.words:
                    segment_dict["words"].append({
                        "word": word.word,
                        "start": word.start,
                        "end": word.end
                    })
            segments_list.append(segment_dict)
        
        print(f"  [Step 3/4] Transcription complete: {segment_count} segments, language: {info.language}")
        
        result = {
            "segments": segments_list,
            "language": info.language
        }
        
        # Perform diarization
        print("  [Step 4/4] Performing speaker diarization (assigning speakers to segments)...")
        print("            This may take a few minutes...")
        try:
            diarize_segments = self.whisperx_diarize_model(audio_path, min_speakers=1, max_speakers=10)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            print("  [Step 4/4] Diarization complete")
        except Exception as e:
            # If diarization fails, try alternative approach
            print("            Retrying with default parameters...")
            try:
                diarize_segments = self.whisperx_diarize_model(audio_path)
                result = whisperx.assign_word_speakers(diarize_segments, result)
                print("  [Step 4/4] Diarization complete")
            except Exception:
                raise RuntimeError(f"WhisperX diarization failed: {str(e)}")
        
        segments = []
        for segment in result.get("segments", []):
            if "speaker" in segment:
                segments.append({
                    'start': float(segment['start']),
                    'end': float(segment['end']),
                    'speaker': segment['speaker']
                })
        
        if not segments:
            raise RuntimeError("WhisperX diarization produced no speaker segments. The audio may be too short or contain no speech.")
        
        return segments
    
    def diarize(self, audio_path: str) -> List[Dict]:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            List of segments with format: [{'start': float, 'end': float, 'speaker': str}, ...]
        """
        method = self.method
        
        if method == "auto":
            method = self._detect_best_method()
        
        if method == "pyannote":
            try:
                return self._diarize_pyannote(audio_path)
            except (RuntimeError, Exception) as e:
                error_msg = str(e)
                # If pyannote fails and we're in auto mode, fall back to WhisperX
                if method == "auto" or "Pipeline failed to load" in error_msg or "Could not download" in error_msg:
                    try:
                        return self._diarize_whisperx(audio_path)
                    except Exception:
                        # If WhisperX also fails, raise the original pyannote error
                        raise RuntimeError(
                            f"Pyannote failed: {error_msg}\n\n"
                            "Tried to fall back to WhisperX but it also failed.\n"
                            "Make sure WhisperX is installed: pip install whisperx"
                        )
                # If explicitly requested pyannote, raise the error
                raise
        elif method == "whisperx":
            return self._diarize_whisperx(audio_path)
        else:
            raise ValueError(f"Unknown diarization method: {method}")
    
    def _detect_best_method(self) -> str:
        """
        Detect the best available diarization method.
        
        Returns:
            "pyannote" or "whisperx"
        """
        token = self.auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        
        if token:
            try:
                from pyannote.audio import Pipeline
                return "pyannote"
            except ImportError:
                pass
        
        try:
            import whisperx
            return "whisperx"
        except ImportError:
            pass
        
        raise RuntimeError(
            "No diarization method available.\n"
            "Install one of:\n"
            "  - pyannote.audio (requires HuggingFace token): pip install pyannote.audio\n"
            "  - WhisperX (no token required): pip install whisperx\n"
            "Or provide --method pyannote or --method whisperx"
        )
    
    def normalize_speaker_ids(self, segments: List[Dict]) -> List[Dict]:
        """
        Normalize speaker IDs to Speaker 1, Speaker 2, etc.
        
        Args:
            segments: List of segments with original speaker IDs
            
        Returns:
            List of segments with normalized speaker IDs
        """
        if not segments:
            return segments
        
        unique_speakers = sorted(set(seg['speaker'] for seg in segments))
        speaker_map = {orig: f"Speaker {i+1}" for i, orig in enumerate(unique_speakers)}
        
        normalized = []
        for seg in segments:
            normalized_seg = seg.copy()
            normalized_seg['speaker'] = speaker_map[seg['speaker']]
            normalized.append(normalized_seg)
        
        return normalized
