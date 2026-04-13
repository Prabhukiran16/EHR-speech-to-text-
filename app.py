import argparse
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from openai import OpenAI
from pyannote.audio import Pipeline
import torch


# Global cache to avoid reloading heavy models repeatedly.
_LOCAL_WHISPER_MODEL = None


def format_timestamp(seconds: float) -> str:
    """Format float seconds to HH:MM:SS."""
    total_seconds = max(0, int(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _load_audio_samples(file_path: str, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
    """Load audio as mono float samples, transcoding through FFmpeg if needed."""
    try:
        return librosa.load(file_path, sr=sample_rate, mono=True)
    except Exception as first_error:
        logging.info("Direct audio load failed (%s); trying FFmpeg transcode.", first_error)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        temp_wav_path = tmp_wav.name

    try:
        ffmpeg_executable = _resolve_ffmpeg_executable()
        subprocess.run(
            [
                ffmpeg_executable,
                "-y",
                "-i",
                file_path,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                temp_wav_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return librosa.load(temp_wav_path, sr=sample_rate, mono=True)
    finally:
        try:
            os.remove(temp_wav_path)
        except OSError:
            pass


def _resolve_ffmpeg_executable() -> str:
    """Find ffmpeg on PATH or in the common Windows WinGet install location."""
    from shutil import which

    executable = which("ffmpeg")
    if executable:
        return executable

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        packages_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        matches = list(packages_root.rglob("ffmpeg.exe"))
        if matches:
            return str(matches[0])

    raise FileNotFoundError(
        "ffmpeg executable not found. Install FFmpeg or add it to PATH."
    )


def diarize_audio(file_path: str) -> List[Dict[str, object]]:
    """Run speaker diarization and return segment metadata.

    Returns a list of dictionaries:
    [{"start": float, "end": float, "speaker": "SPEAKER_00"}, ...]
    """
    token = os.getenv("HF_TOKEN") or os.getenv("PYANNOTE_TOKEN")
    if not token:
        raise ValueError(
            "Missing Hugging Face token. Set HF_TOKEN or PYANNOTE_TOKEN environment variable."
        )

    logging.info("Loading pyannote diarization pipeline...")
    # pyannote changed auth arg name across versions; support both.
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", token=token
        )
    except TypeError:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=token
        )

    logging.info("Running speaker diarization on input audio...")
    waveform, sample_rate = _load_audio_samples(file_path, sample_rate=16000)
    audio_input = {
        "waveform": torch.from_numpy(waveform).unsqueeze(0),
        "sample_rate": sample_rate,
    }
    diarization = pipeline(audio_input)
    annotation = getattr(diarization, "speaker_diarization", diarization)

    segments: List[Dict[str, object]] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        segments.append(
            {
                "start": float(turn.start),
                "end": float(turn.end),
                "speaker": str(speaker),
            }
        )

    if not segments:
        logging.warning("No diarization segments were detected.")

    logging.info("Diarization complete. Detected %d segments.", len(segments))
    return segments


def extract_audio_segment(file_path: str, start: float, end: float) -> str:
    """Extract an audio chunk for [start, end] (in seconds) into a temp WAV file path."""
    samples, sr = _load_audio_samples(file_path, sample_rate=16000)
    start_idx = int(max(0, start) * sr)
    end_idx = int(max(start, end) * sr)
    chunk = samples[start_idx:end_idx]

    if chunk.size == 0:
        chunk = np.zeros(int(0.25 * sr), dtype=np.float32)

    tmp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_file.close()
    sf.write(tmp_file.name, chunk, sr)
    return tmp_file.name


def transcribe_api(audio_segment: str) -> str:
    """Transcribe an audio segment WAV path using OpenAI gpt-4o-transcribe."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY environment variable.")

    client = OpenAI(api_key=api_key)

    with open(audio_segment, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="gpt-4o-transcribe",
            file=audio_file,
        )
    return (response.text or "").strip()


def _load_local_whisper_model(model_size: str = "base") -> WhisperModel:
    """Lazy-load Faster-Whisper model once."""
    global _LOCAL_WHISPER_MODEL
    if _LOCAL_WHISPER_MODEL is None:
        logging.info("Loading Faster-Whisper model (%s)...", model_size)
        _LOCAL_WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _LOCAL_WHISPER_MODEL


def transcribe_local(audio_segment: str) -> str:
    """Transcribe an audio segment WAV path using local Faster-Whisper model."""
    model = _load_local_whisper_model()
    segments, _ = model.transcribe(audio_segment)
    text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
    return text


def _map_speakers(segments: List[Dict[str, object]]) -> Dict[str, str]:
    """Normalize diarization speakers and map to domain labels.

    Flow:
    1. Raw diarization labels -> Speaker 1, Speaker 2, ...
    2. Speaker 1 -> Doctor, Speaker 2 -> Patient
    3. Additional speakers keep Speaker N labels
    """
    ordered_unique: List[str] = []
    for seg in segments:
        raw = str(seg["speaker"])
        if raw not in ordered_unique:
            ordered_unique.append(raw)

    raw_to_normalized: Dict[str, str] = {
        raw: f"Speaker {idx}" for idx, raw in enumerate(ordered_unique, start=1)
    }

    normalized_to_domain: Dict[str, str] = {
        "Speaker 1": "Doctor",
        "Speaker 2": "Patient",
    }

    mapping: Dict[str, str] = {
        raw: normalized_to_domain.get(normalized, normalized)
        for raw, normalized in raw_to_normalized.items()
    }

    return mapping


def _build_outputs(
    file_path: str, diarized_segments: List[Dict[str, object]]
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Create transcript text lines and JSON objects from diarized segments."""
    speaker_map = _map_speakers(diarized_segments)
    text_lines: List[str] = []
    json_records: List[Dict[str, str]] = []

    for i, segment in enumerate(diarized_segments, start=1):
        start = float(segment["start"])
        end = float(segment["end"])
        raw_speaker = str(segment["speaker"])
        speaker = speaker_map.get(raw_speaker, raw_speaker)

        logging.info(
            "Processing segment %d/%d [%.2fs - %.2fs] speaker=%s",
            i,
            len(diarized_segments),
            start,
            end,
            speaker,
        )

        audio_chunk_path = extract_audio_segment(file_path, start, end)

        try:
            transcript = transcribe_api(audio_chunk_path)
            if not transcript:
                raise RuntimeError("OpenAI API returned empty transcript.")
        except Exception as api_error:
            logging.warning(
                "API transcription failed (%s). Switching to local Faster-Whisper.",
                api_error,
            )
            transcript = transcribe_local(audio_chunk_path)
        finally:
            try:
                os.remove(audio_chunk_path)
            except OSError:
                logging.warning("Could not delete temp segment file: %s", audio_chunk_path)

        if not transcript:
            transcript = "[No speech detected]"

        start_fmt = format_timestamp(start)
        end_fmt = format_timestamp(end)

        text_lines.append(f"[{start_fmt} - {end_fmt}] {speaker}: {transcript}")
        json_records.append(
            {
                "start": start_fmt,
                "end": end_fmt,
                "speaker": speaker,
                "text": transcript,
            }
        )

    return text_lines, json_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Doctor-Patient Conversation Transcription with Speaker Identification"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="audio.wav",
        help="Path to input audio file (default: audio.wav)",
    )
    parser.add_argument(
        "--output-text",
        default="output.txt",
        help="Text transcript output path (default: output.txt)",
    )
    parser.add_argument(
        "--output-json",
        default="output.json",
        help="JSON transcript output path (default: output.json)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    input_file = args.input
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input audio file not found: {input_file}")

    logging.info("Starting transcription pipeline for: %s", input_file)

    try:
        diarized_segments = diarize_audio(input_file)
        text_lines, json_records = _build_outputs(input_file, diarized_segments)

        with open(args.output_text, "w", encoding="utf-8") as txt_file:
            txt_file.write("\n".join(text_lines) + ("\n" if text_lines else ""))

        with open(args.output_json, "w", encoding="utf-8") as json_file:
            json.dump(json_records, json_file, indent=2, ensure_ascii=False)

        logging.info("Transcription complete.")
        logging.info("Saved text output to: %s", args.output_text)
        logging.info("Saved JSON output to: %s", args.output_json)

    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
