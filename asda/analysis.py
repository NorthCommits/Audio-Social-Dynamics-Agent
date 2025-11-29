"""
Role inference and metrics computation module.
"""

from typing import Dict, List
import numpy as np


class ConversationAnalyzer:
    """
    Analyzes conversation dynamics and infers speaker roles.
    """
    
    def compute_metrics(self, features: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        Compute metrics and infer roles for each speaker.
        
        Args:
            features: Dictionary mapping speaker IDs to their features
            
        Returns:
            Dictionary with metrics and roles for each speaker
        """
        if not features:
            return {}
        
        metrics = {}
        
        for speaker, speaker_features in features.items():
            metrics[speaker] = {
                'speaking_time': round(speaker_features['speaking_time'], 2),
                'turns': speaker_features['turns'],
                'interruptions': speaker_features['interruptions'],
                'avg_response_latency': round(speaker_features['avg_response_latency'], 3) if speaker_features['avg_response_latency'] != float('inf') else None,
                'avg_energy': round(speaker_features['avg_energy'], 4),
                'avg_pitch_variance': round(speaker_features['avg_pitch_variance'], 4),
                'silence_ratio': round(speaker_features['silence_ratio'], 3)
            }
        
        roles = self._infer_roles(features)
        
        for speaker in metrics:
            metrics[speaker]['role'] = roles.get(speaker, 'Participant')
        
        return metrics
    
    def _infer_roles(self, features: Dict[str, Dict]) -> Dict[str, str]:
        """
        Infer speaker roles based on features using rule-based logic.
        
        Args:
            features: Dictionary mapping speaker IDs to their features
            
        Returns:
            Dictionary mapping speaker IDs to their inferred roles
        """
        if not features:
            return {}
        
        roles = {}
        speakers = list(features.keys())
        
        if len(speakers) == 0:
            return roles
        
        speaking_times = {s: features[s]['speaking_time'] for s in speakers}
        response_latencies = {s: features[s]['avg_response_latency'] for s in speakers if features[s]['avg_response_latency'] != float('inf')}
        turn_counts = {s: features[s]['turns'] for s in speakers}
        interruption_counts = {s: features[s]['interruptions'] for s in speakers}
        silence_ratios = {s: features[s]['silence_ratio'] for s in speakers}
        
        dominant_speaker = max(speaking_times.items(), key=lambda x: x[1])[0] if speaking_times else None
        
        leader_speaker = None
        if response_latencies and turn_counts:
            leader_scores = {}
            for speaker in speakers:
                if speaker in response_latencies:
                    latency_score = 1.0 / (1.0 + response_latencies[speaker])
                    turn_score = turn_counts[speaker] / max(turn_counts.values()) if max(turn_counts.values()) > 0 else 0
                    leader_scores[speaker] = latency_score * 0.6 + turn_score * 0.4
            if leader_scores:
                leader_speaker = max(leader_scores.items(), key=lambda x: x[1])[0]
        
        passive_speaker = None
        if silence_ratios and speaking_times:
            passive_scores = {}
            for speaker in speakers:
                silence_score = silence_ratios[speaker]
                talk_score = 1.0 - (speaking_times[speaker] / max(speaking_times.values())) if max(speaking_times.values()) > 0 else 0
                passive_scores[speaker] = silence_score * 0.7 + talk_score * 0.3
            if passive_scores:
                passive_speaker = max(passive_scores.items(), key=lambda x: x[1])[0]
        
        assertive_speaker = None
        if interruption_counts:
            max_interruptions = max(interruption_counts.values())
            if max_interruptions > 0:
                assertive_speaker = max(interruption_counts.items(), key=lambda x: x[1])[0]
        
        for speaker in speakers:
            role_parts = []
            
            if speaker == dominant_speaker:
                role_parts.append('Dominant')
            
            if speaker == leader_speaker:
                role_parts.append('Leader')
            
            if speaker == passive_speaker:
                role_parts.append('Passive')
            
            if speaker == assertive_speaker and interruption_counts[speaker] > 0:
                role_parts.append('Assertive')
            
            if not role_parts:
                role_parts.append('Participant')
            
            roles[speaker] = ', '.join(role_parts)
        
        return roles
    
    def get_structured_metrics(self, metrics: Dict[str, Dict]) -> Dict:
        """
        Get structured metrics dictionary for LLM summarization.
        
        Args:
            metrics: Dictionary with metrics for each speaker
            
        Returns:
            Structured dictionary with all metrics
        """
        return {
            'speakers': metrics,
            'total_speakers': len(metrics),
            'total_duration': sum(m['speaking_time'] for m in metrics.values()),
            'total_turns': sum(m['turns'] for m in metrics.values()),
            'total_interruptions': sum(m['interruptions'] for m in metrics.values())
        }

