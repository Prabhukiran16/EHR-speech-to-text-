# Doctor-Patient Conversation Transcription System

This project transcribes a two-speaker doctor-patient conversation and produces:
- `output.txt` with timestamped speaker-labeled lines
- `output.json` with structured records

## Features
- Speaker diarization with `pyannote.audio`
- Hybrid STT:
  - Primary: OpenAI `gpt-4o-transcribe`
  - Fallback: local `faster-whisper`
- Automatic segment extraction using `librosa` + `soundfile`
- Speaker mapping:
  - First detected speaker -> Doctor
  - Second detected speaker -> Patient
- CLI support for custom input and output paths
- Logging and robust error handling

## Setup
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Set environment variables:

```bash
set OPENAI_API_KEY=your_openai_key
set HF_TOKEN=your_huggingface_token
```

Notes:
- `HF_TOKEN` (or `PYANNOTE_TOKEN`) is required by `pyannote.audio`.
- Ensure your Hugging Face account has accepted the model terms for `pyannote/speaker-diarization-3.1`.
- `librosa` and `soundfile` are used for audio chunking, so no extra FFmpeg step is required for this implementation.

## Run
Default input (`audio.wav`):

```bash
python app.py
```

Custom input and outputs:

```bash
python app.py input_audio.wav --output-text output.txt --output-json output.json
```

## Output format
Text output line format:

```text
[HH:MM:SS - HH:MM:SS] Doctor: sentence
[HH:MM:SS - HH:MM:SS] Patient: sentence
```

JSON output format:

```json
[
  {
    "start": "00:00:00",
    "end": "00:00:04",
    "speaker": "Doctor",
    "text": "What symptoms do you have?"
  }
]
```
