#!/usr/bin/env python3
"""
Voice Synthesis Module

Production-grade voice synthesis using ElevenLabs API.
Handles batch processing, multiple voices, and emotion control.

Author: Joshua Penn
"""

import asyncio
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import os

from elevenlabs import ElevenLabs

logger = logging.getLogger(__name__)


@dataclass
class VoiceResult:
    """Result from voice synthesis."""
    path: Path
    duration: float
    cost: float
    characters: int


@dataclass
class VoiceConfig:
    """Configuration for voice synthesis."""
    voice_id: str
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.0
    use_speaker_boost: bool = True


class VoiceSynthesizer:
    """
    Production voice synthesizer with ElevenLabs.

    Features:
    - Multiple voice presets
    - Emotion and style control
    - Batch processing for long scripts
    - Automatic chunking for API limits
    - Cost tracking per character
    """

    # Voice presets for different content types
    VOICE_PRESETS = {
        "narrator": VoiceConfig(
            voice_id="pNInz6obpgDQGcFmaJgB",  # Adam
            stability=0.7,
            similarity_boost=0.8
        ),
        "dramatic": VoiceConfig(
            voice_id="ErXwobaYiN019PkySvjV",  # Antoni
            stability=0.5,
            similarity_boost=0.75,
            style=0.3
        ),
        "energetic": VoiceConfig(
            voice_id="VR6AewLTigWG4xSOukaG",  # Arnold
            stability=0.4,
            similarity_boost=0.8,
            style=0.5
        ),
        "commentator": VoiceConfig(
            voice_id="custom_wonderboy",  # Custom trained
            stability=0.6,
            similarity_boost=0.85
        )
    }

    MAX_CHARS_PER_REQUEST = 5000
    COST_PER_CHAR = 0.00003  # Approximate ElevenLabs cost

    def __init__(self, api_client):
        self.api_client = api_client
        self.client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

    async def synthesize(
        self,
        text: str,
        voice_id: str = "narrator",
        output_path: Path = Path("output.mp3"),
        emotion: Optional[str] = None
    ) -> VoiceResult:
        """
        Synthesize speech from text.

        Args:
            text: Text to convert to speech
            voice_id: Voice preset name or ElevenLabs voice ID
            output_path: Where to save the audio
            emotion: Optional emotion modifier

        Returns:
            VoiceResult with audio file and metadata
        """
        # Get voice config
        if voice_id in self.VOICE_PRESETS:
            config = self.VOICE_PRESETS[voice_id]
        else:
            config = VoiceConfig(voice_id=voice_id)

        # Apply emotion modifiers
        if emotion:
            text = self._apply_emotion(text, emotion)

        # Handle long text by chunking
        if len(text) > self.MAX_CHARS_PER_REQUEST:
            return await self._synthesize_long(text, config, output_path)

        return await self._synthesize_chunk(text, config, output_path)

    async def synthesize_batch(
        self,
        segments: list[dict],
        output_dir: Path,
        default_voice: str = "narrator"
    ) -> list[VoiceResult]:
        """
        Synthesize multiple voice segments.

        Args:
            segments: List of {"text": str, "voice": str, "filename": str}
            output_dir: Directory to save audio files
            default_voice: Fallback voice if not specified

        Returns:
            List of VoiceResults
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for i, segment in enumerate(segments):
            text = segment.get("text", "")
            voice = segment.get("voice", default_voice)
            filename = segment.get("filename", f"segment_{i:03d}.mp3")
            output_path = output_dir / filename

            logger.info(f"Synthesizing segment {i+1}/{len(segments)}: {filename}")

            try:
                result = await self.synthesize(text, voice, output_path)
                results.append(result)
                await asyncio.sleep(0.5)  # Rate limiting
            except Exception as e:
                logger.error(f"Failed to synthesize {filename}: {e}")

        total_cost = sum(r.cost for r in results)
        total_chars = sum(r.characters for r in results)
        logger.info(f"Batch complete: {len(results)} segments, {total_chars} chars, ${total_cost:.2f}")

        return results

    async def _synthesize_chunk(
        self,
        text: str,
        config: VoiceConfig,
        output_path: Path
    ) -> VoiceResult:
        """Synthesize a single chunk of text."""

        audio = self.client.text_to_speech.convert(
            voice_id=config.voice_id,
            text=text,
            model_id="eleven_turbo_v2_5",
            voice_settings={
                "stability": config.stability,
                "similarity_boost": config.similarity_boost,
                "style": config.style,
                "use_speaker_boost": config.use_speaker_boost
            }
        )

        # Save audio
        with open(output_path, "wb") as f:
            for chunk in audio:
                f.write(chunk)

        # Calculate duration (approximate)
        duration = len(text) / 15  # ~15 chars per second
        cost = len(text) * self.COST_PER_CHAR

        return VoiceResult(
            path=output_path,
            duration=duration,
            cost=cost,
            characters=len(text)
        )

    async def _synthesize_long(
        self,
        text: str,
        config: VoiceConfig,
        output_path: Path
    ) -> VoiceResult:
        """Synthesize long text by chunking and concatenating."""
        import tempfile
        from pydub import AudioSegment

        # Split into chunks at sentence boundaries
        chunks = self._split_text(text)
        temp_files = []
        total_cost = 0

        with tempfile.TemporaryDirectory() as temp_dir:
            for i, chunk in enumerate(chunks):
                chunk_path = Path(temp_dir) / f"chunk_{i:03d}.mp3"
                result = await self._synthesize_chunk(chunk, config, chunk_path)
                temp_files.append(chunk_path)
                total_cost += result.cost
                await asyncio.sleep(0.3)  # Rate limiting

            # Concatenate all chunks
            combined = AudioSegment.empty()
            for temp_file in temp_files:
                segment = AudioSegment.from_mp3(temp_file)
                combined += segment

            combined.export(output_path, format="mp3")

        duration = len(combined) / 1000  # ms to seconds

        return VoiceResult(
            path=output_path,
            duration=duration,
            cost=total_cost,
            characters=len(text)
        )

    def _split_text(self, text: str) -> list[str]:
        """Split text into chunks at sentence boundaries."""
        import re

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) < self.MAX_CHARS_PER_REQUEST:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _apply_emotion(self, text: str, emotion: str) -> str:
        """Apply SSML-like emotion markers."""
        # ElevenLabs responds to certain text patterns
        emotion_prefixes = {
            "excited": "[Speaking with excitement and energy] ",
            "serious": "[Speaking in a serious, measured tone] ",
            "sad": "[Speaking with a somber, reflective tone] ",
            "dramatic": "[Speaking dramatically with emphasis] "
        }
        prefix = emotion_prefixes.get(emotion, "")
        return prefix + text
