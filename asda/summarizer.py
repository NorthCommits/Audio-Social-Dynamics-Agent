"""
LLM-based summarization module.
"""

import os
import json
from typing import Dict
from openai import OpenAI
from dotenv import load_dotenv


class ConversationSummarizer:
    """
    Generates natural language summaries using LLM.
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize summarizer with OpenAI API.
        
        Args:
            api_key: OpenAI API key (if None, loads from .env)
        """
        load_dotenv()
        
        if api_key is None:
            api_key = os.getenv('OPENAI_API_KEY')
        
        if not api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env file.")
        
        self.client = OpenAI(api_key=api_key)
    
    def generate_summary(self, structured_metrics: Dict) -> str:
        """
        Generate natural language summary from metrics.
        
        Args:
            structured_metrics: Structured metrics dictionary
            
        Returns:
            Natural language summary string
        """
        prompt = self._build_prompt(structured_metrics)
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert in analyzing conversation dynamics and social interactions. Provide clear, insightful summaries of conversation patterns."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            summary = response.choices[0].message.content.strip()
            return summary
            
        except Exception as e:
            raise RuntimeError(f"Failed to generate summary: {str(e)}")
    
    def _build_prompt(self, structured_metrics: Dict) -> str:
        """
        Build prompt for LLM from structured metrics.
        
        Args:
            structured_metrics: Structured metrics dictionary
            
        Returns:
            Formatted prompt string
        """
        metrics_json = json.dumps(structured_metrics, indent=2)
        
        prompt = f"""Analyze the following conversation metrics and provide a medium-length (3-5 sentences) natural language summary describing the conversation dynamics.

Focus on:
- Who dominated the conversation (speaking time)
- Who showed leadership (quick responses, high turn count)
- Who was passive (low speaking time, high silence)
- Interruption patterns (competitive vs cooperative)
- Overall tone and dynamics

Metrics:
{metrics_json}

Provide a clear, insightful summary:"""
        
        return prompt

