# Audio Social Dynamics Agent (ASDA)

A CLI tool for analyzing multi-speaker audio conversations to extract conversation dynamics such as dominance, leadership, passivity, interruptions, and overall tone.

## Features

- **Speaker Diarization**: Automatically identifies and segments speakers using pre-trained models
- **Feature Extraction**: Computes speaking time, turns, interruptions, response latency, speech energy, pitch variance, and silence ratio
- **Role Inference**: Automatically infers speaker roles (Dominant, Leader, Passive, Assertive) based on conversation patterns
- **Natural Language Summary**: Generates insightful summaries using LLM analysis
- **Formatted Output**: Beautiful terminal tables and summaries

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Audio-Social-Dynamics-Agent
```

2. Install base dependencies:
```bash
pip install -r requirements.txt
```

3. Install at least one diarization method:

   **Option A: WhisperX (Recommended - No HuggingFace token required)**
   ```bash
   pip install whisperx
   ```

   **Option B: pyannote.audio (Requires HuggingFace token)**
   ```bash
   pip install pyannote.audio
   ```
   Then accept model terms and get a token:
   - Visit https://huggingface.co/pyannote/speaker-diarization-3.1 to accept terms
   - Visit https://huggingface.co/pyannote/segmentation-3.0 to accept terms
   - Visit https://huggingface.co/pyannote/embedding to accept terms
   - Create a token at https://huggingface.co/settings/tokens
   - Set it: `export HF_TOKEN=your_token`

4. Set up your OpenAI API key in `.env`:
```
OPENAI_API_KEY=your_api_key_here
```

## Usage

### Basic Usage (Auto-detect best method)

```bash
asda analyze /path/to/audio.wav
```

### Specify Diarization Method

**Using WhisperX (no token required):**
```bash
asda analyze /path/to/audio.wav --method whisperx
```

**Using pyannote.audio (requires HuggingFace token):**
```bash
asda analyze /path/to/audio.wav --method pyannote --hf-token your_token
```

Or set the token as an environment variable:
```bash
export HF_TOKEN=your_token
asda analyze /path/to/audio.wav --method pyannote
```

### Supported Audio Formats

- WAV
- MP3
- FLAC
- M4A

## Output

ASDA provides two main outputs:

1. **Metrics Table**: Shows speaking time, turns, interruptions, and inferred roles for each speaker
2. **Summary**: A natural language analysis describing conversation dynamics

## Project Structure

```
asda/
  cli.py              # Command-line interface
  diarization.py      # Speaker diarization
  features.py         # Feature extraction
  analysis.py         # Role inference and metrics
  summarizer.py       # LLM-based summarization
  utils/
    audio_loader.py   # Audio loading utilities
tests/                # Test files
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (optional, for faster processing)

## Error Handling

ASDA includes robust error handling for:
- Missing audio files
- Unsupported audio formats
- Silent or empty audio files
- API failures
- Diarization errors

## License

MIT

