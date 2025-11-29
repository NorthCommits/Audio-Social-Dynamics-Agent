"""
Command-line interface for ASDA.
"""

import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.table import Table

from asda.diarization import SpeakerDiarizer
from asda.features import FeatureExtractor
from asda.analysis import ConversationAnalyzer
from asda.summarizer import ConversationSummarizer
from asda.utils.audio_loader import load_audio


console = Console()


def analyze_audio(audio_path: str, hf_token: str = None, method: str = "auto"):
    """
    Main analysis function.
    
    Args:
        audio_path: Path to audio file
        hf_token: HuggingFace token for pyannote models (optional)
        method: Diarization method - "pyannote", "whisperx", or "auto" (default: auto)
    """
    try:
        console.print(f"[bold blue]Loading audio: {audio_path}[/bold blue]")
        waveform, sample_rate = load_audio(audio_path)
        duration = len(waveform) / sample_rate
        console.print(f"[green]Audio loaded: {duration:.2f} seconds[/green]")
        
        console.print(f"[bold blue]Performing speaker diarization (method: {method})...[/bold blue]")
        diarizer = SpeakerDiarizer(method=method, auth_token=hf_token)
        segments = diarizer.diarize(audio_path)
        console.print("[green]Diarization complete[/green]")
        segments = diarizer.normalize_speaker_ids(segments)
        console.print(f"[green]Found {len(set(seg['speaker'] for seg in segments))} speakers, {len(segments)} segments[/green]")
        
        if not segments:
            console.print("[red]No speech segments detected in audio[/red]")
            return
        
        console.print("[bold blue]Extracting conversation features...[/bold blue]")
        feature_extractor = FeatureExtractor(waveform, sample_rate)
        features = feature_extractor.extract_features(segments)
        console.print("[green]Features extracted[/green]")
        
        console.print("[bold blue]Computing metrics and inferring roles...[/bold blue]")
        analyzer = ConversationAnalyzer()
        metrics = analyzer.compute_metrics(features)
        structured_metrics = analyzer.get_structured_metrics(metrics)
        console.print("[green]Metrics computed[/green]")
        
        console.print("\n[bold cyan]Metrics Table[/bold cyan]")
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Speaker", style="cyan")
        table.add_column("Speaking Time (s)", justify="right")
        table.add_column("Turns", justify="right")
        table.add_column("Interruptions", justify="right")
        table.add_column("Role", style="yellow")
        
        for speaker in sorted(metrics.keys()):
            m = metrics[speaker]
            table.add_row(
                speaker,
                str(m['speaking_time']),
                str(m['turns']),
                str(m['interruptions']),
                m['role']
            )
        
        console.print(table)
        
        console.print("\n[bold blue]Generating summary...[/bold blue]")
        summarizer = ConversationSummarizer()
        summary = summarizer.generate_summary(structured_metrics)
        console.print("[green]Summary generated[/green]")
        
        console.print("\n[bold cyan]Summary[/bold cyan]")
        console.print(summary)
        console.print()
        
    except FileNotFoundError as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        sys.exit(1)
    except ValueError as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        sys.exit(1)
    except RuntimeError as e:
        error_msg = str(e)
        if "HuggingFace authentication required" in error_msg:
            console.print(f"[red]{error_msg}[/red]")
        else:
            console.print(f"[red]Error: {error_msg}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {str(e)}[/red]")
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Audio Social Dynamics Agent (ASDA) - Analyze conversation dynamics in multi-speaker audio"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    analyze_parser = subparsers.add_parser('analyze', help='Analyze audio file', aliases=['analyse'])
    analyze_parser.add_argument(
        'audio_path',
        type=str,
        help='Path to audio file (WAV, MP3, FLAC, M4A)'
    )
    analyze_parser.add_argument(
        '--method',
        type=str,
        choices=['auto', 'pyannote', 'whisperx'],
        default='auto',
        help='Diarization method: auto (detect best), pyannote (requires HF token), or whisperx (no token)'
    )
    analyze_parser.add_argument(
        '--hf-token',
        type=str,
        default=None,
        help='HuggingFace token for pyannote models (optional, only needed for pyannote method)'
    )
    
    args = parser.parse_args()
    
    if args.command in ['analyze', 'analyse']:
        analyze_audio(args.audio_path, args.hf_token, args.method)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()

