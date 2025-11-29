"""
Feature extraction module for conversation dynamics.
"""

import numpy as np
import librosa
from typing import List, Dict, Tuple
from collections import defaultdict


class FeatureExtractor:
    """
    Extracts conversation features from diarized segments.
    """
    
    def __init__(self, waveform: np.ndarray, sample_rate: float):
        """
        Initialize feature extractor.
        
        Args:
            waveform: Audio waveform
            sample_rate: Sample rate of audio
        """
        self.waveform = waveform
        self.sample_rate = sample_rate
        self.duration = len(waveform) / sample_rate
    
    def extract_features(self, segments: List[Dict]) -> Dict[str, Dict]:
        """
        Extract features for each speaker.
        
        Args:
            segments: List of diarized segments
            
        Returns:
            Dictionary mapping speaker IDs to their features
        """
        speaker_features = defaultdict(lambda: {
            'speaking_time': 0.0,
            'turns': 0,
            'interruptions': 0,
            'response_latencies': [],
            'speech_energy': [],
            'pitch_variance': [],
            'silence_ratio': 0.0
        })
        
        if not segments:
            return dict(speaker_features)
        
        sorted_segments = sorted(segments, key=lambda x: x['start'])
        
        for i, seg in enumerate(sorted_segments):
            speaker = seg['speaker']
            start_time = seg['start']
            end_time = seg['end']
            duration = end_time - start_time
            
            speaker_features[speaker]['speaking_time'] += duration
            speaker_features[speaker]['turns'] += 1
            
            start_sample = int(start_time * self.sample_rate)
            end_sample = int(end_time * self.sample_rate)
            segment_audio = self.waveform[start_sample:end_sample]
            
            if len(segment_audio) > 0:
                energy = self._compute_energy(segment_audio)
                speaker_features[speaker]['speech_energy'].append(energy)
                
                pitch_var = self._compute_pitch_variance(segment_audio)
                if pitch_var is not None:
                    speaker_features[speaker]['pitch_variance'].append(pitch_var)
            
            if i < len(sorted_segments) - 1:
                next_seg = sorted_segments[i + 1]
                if next_seg['speaker'] == speaker:
                    gap = next_seg['start'] - end_time
                    if gap > 0:
                        speaker_features[speaker]['response_latencies'].append(gap)
                else:
                    gap = next_seg['start'] - end_time
                    if gap > 0:
                        speaker_features[next_seg['speaker']]['response_latencies'].append(gap)
            
            if i > 0:
                prev_seg = sorted_segments[i - 1]
                if prev_seg['speaker'] != speaker and prev_seg['end'] > start_time:
                    overlap = prev_seg['end'] - start_time
                    if overlap > 0.1:
                        speaker_features[speaker]['interruptions'] += 1
        
        for speaker in speaker_features:
            features = speaker_features[speaker]
            
            if features['speech_energy']:
                features['avg_energy'] = np.mean(features['speech_energy'])
            else:
                features['avg_energy'] = 0.0
            
            if features['pitch_variance']:
                features['avg_pitch_variance'] = np.mean(features['pitch_variance'])
            else:
                features['avg_pitch_variance'] = 0.0
            
            if features['response_latencies']:
                features['avg_response_latency'] = np.mean(features['response_latencies'])
            else:
                features['avg_response_latency'] = float('inf')
            
            total_speaking_time = features['speaking_time']
            features['silence_ratio'] = 1.0 - (total_speaking_time / self.duration) if self.duration > 0 else 1.0
            
            del features['speech_energy']
            del features['pitch_variance']
            del features['response_latencies']
        
        return dict(speaker_features)
    
    def _compute_energy(self, segment_audio: np.ndarray) -> float:
        """
        Compute RMS energy of audio segment.
        
        Args:
            segment_audio: Audio segment
            
        Returns:
            RMS energy value
        """
        if len(segment_audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(segment_audio ** 2)))
    
    def _compute_pitch_variance(self, segment_audio: np.ndarray) -> float:
        """
        Compute pitch variance (F0 contour variance).
        
        Args:
            segment_audio: Audio segment
            
        Returns:
            Pitch variance or None if pitch cannot be detected
        """
        if len(segment_audio) < 1024:
            return None
        
        try:
            pitches, magnitudes = librosa.piptrack(
                y=segment_audio,
                sr=self.sample_rate,
                threshold=0.1
            )
            
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if len(pitch_values) > 1:
                return float(np.var(pitch_values))
            return None
            
        except Exception:
            return None

