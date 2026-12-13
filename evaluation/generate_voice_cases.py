#!/usr/bin/env python3
"""Generate realistic multi-speaker English (.m4a) and Persian (.mp3) voice recordings
for every meeting in data/synthetic/bilingual_multimodal_dataset.json.

- English: macOS `say` (Samantha, Daniel, Fred, Moira) + `afconvert` -> compact AAC .m4a
- Persian: Microsoft `edge-tts` neural voices (fa-IR-DilaraNeural, fa-IR-FaridNeural) -> .mp3
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from backend.services.audio_transcribe import resolve_audio_mime, validate_audio_payload
from evaluation.eval_meeting_rag import TURN_PATTERN

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "data" / "synthetic" / "bilingual_multimodal_dataset.json"
AUDIO_DIR = REPO_ROOT / "data" / "synthetic" / "audio"

EN_VOICES = ["Samantha", "Daniel", "Fred", "Moira"]
FA_VOICES = ["fa-IR-DilaraNeural", "fa-IR-FaridNeural"]


def _clean_for_speech(text: str) -> str:
    # Make technical tokens readable to TTS engines while preserving meaning
    cleaned = re.sub(r"\[[^\]]+\]\s*", "", text)
    cleaned = cleaned.replace("sk-proj-", "s k proj ")
    cleaned = cleaned.replace("ghp_", "g h p ")
    return cleaned.strip()


def _parse_speaker_turns(transcript: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for m in TURN_PATTERN.finditer(transcript.strip()):
        speaker = m.group(2).strip()
        spoken = _clean_for_speech(m.group(3).strip())
        if spoken:
            turns.append((speaker, spoken))
    return turns


def _synthesize_en_m4a(turns: list[tuple[str, str]], out_path: Path) -> None:
    speaker_voice: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        wav_paths: list[Path] = []
        for idx, (speaker, spoken) in enumerate(turns):
            if speaker not in speaker_voice:
                speaker_voice[speaker] = EN_VOICES[len(speaker_voice) % len(EN_VOICES)]
            voice = speaker_voice[speaker]
            aiff_path = tmp / f"turn_{idx}.aiff"
            wav_path = tmp / f"turn_{idx}.wav"
            subprocess.run(
                ["say", "-v", voice, "-o", str(aiff_path), spoken],
                check=True,
            )
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", str(aiff_path), str(wav_path)],
                check=True,
            )
            wav_paths.append(wav_path)

        combined_wav = tmp / "combined.wav"
        silence_frames = b"\x00\x00" * int(22050 * 0.25)
        with wave.open(str(combined_wav), "wb") as out_wav:
            out_wav.setnchannels(1)
            out_wav.setsampwidth(2)
            out_wav.setframerate(22050)
            for wp in wav_paths:
                with wave.open(str(wp), "rb") as w:
                    out_wav.writeframes(w.readframes(w.getnframes()))
                    out_wav.writeframes(silence_frames)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["afconvert", "-f", "m4af", "-d", "aac", "-b", "32000", str(combined_wav), str(out_path)],
            check=True,
        )


async def _synthesize_fa_mp3(turns: list[tuple[str, str]], out_path: Path) -> None:
    import edge_tts

    speaker_voice: dict[str, str] = {}
    chunks: list[bytes] = []
    for speaker, spoken in turns:
        if speaker not in speaker_voice:
            # Prefer female voice if خانم appears, else alternate
            if "خانم" in speaker:
                speaker_voice[speaker] = "fa-IR-DilaraNeural"
            else:
                speaker_voice[speaker] = FA_VOICES[len(speaker_voice) % len(FA_VOICES)]
        voice = speaker_voice[speaker]
        communicate = edge_tts.Communicate(spoken, voice)
        buf = bytearray()
        async for msg in communicate.stream():
            if msg["type"] == "audio":
                buf.extend(msg["data"])
        if buf:
            chunks.append(bytes(buf))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join(chunks))


async def generate_all(force: bool = False) -> list[dict]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for meeting in dataset["meetings"]:
        rel_audio = Path(meeting["audio_file"])
        out_path = REPO_ROOT / rel_audio
        turns = _parse_speaker_turns(meeting["transcript"])

        if force or not out_path.exists() or out_path.stat().st_size == 0:
            if meeting["language"] == "en":
                _synthesize_en_m4a(turns, out_path)
            else:
                await _synthesize_fa_mp3(turns, out_path)

        data = out_path.read_bytes()
        mime = resolve_audio_mime(out_path.name, None, lang=meeting["language"])
        validate_audio_payload(data, mime, lang=meeting["language"])

        manifest.append(
            {
                "meeting_id": meeting["id"],
                "language": meeting["language"],
                "scenario": meeting["scenario"],
                "audio_file": str(rel_audio),
                "mime_type": mime,
                "size_bytes": len(data),
                "turns_synthesized": len(turns),
            }
        )
        print(f"Generated/verified {rel_audio} ({mime}, {len(data) / 1024:.1f} KB, {len(turns)} turns)")

    return manifest


def main() -> None:
    force = "--force" in sys.argv
    manifest = asyncio.run(generate_all(force=force))
    print(f"\nTotal audio test cases ready: {len(manifest)}")


if __name__ == "__main__":
    main()
