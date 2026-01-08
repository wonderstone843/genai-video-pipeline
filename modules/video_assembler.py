#!/usr/bin/env python3
"""
Video Assembly Module

Assembles final video from images and audio using FFmpeg.
Handles timing synchronization, transitions, and effects.

Author: Joshua Penn
"""

import asyncio
import subprocess
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import json

logger = logging.getLogger(__name__)


@dataclass
class TimingMark:
    """Timing mark for image-audio synchronization."""
    image_index: int
    start_time: float
    duration: float


@dataclass
class VideoConfig:
    """Video output configuration."""
    resolution: tuple = (1920, 1080)
    fps: int = 30
    codec: str = "libx264"
    audio_codec: str = "aac"
    quality: int = 23  # CRF value (lower = better)


class VideoAssembler:
    """
    Production video assembler using FFmpeg.

    Features:
    - Image sequence to video conversion
    - Audio synchronization
    - Ken Burns effect (pan/zoom)
    - Crossfade transitions
    - Multiple output formats
    """

    def __init__(self, config: Optional[VideoConfig] = None):
        self.config = config or VideoConfig()
        self._verify_ffmpeg()

    def _verify_ffmpeg(self):
        """Verify FFmpeg is installed."""
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                check=True
            )
        except FileNotFoundError:
            raise RuntimeError("FFmpeg not found. Please install FFmpeg.")

    async def assemble(
        self,
        images_dir: Path,
        audio_path: Path,
        output_path: Path,
        timing: Optional[list[TimingMark]] = None,
        add_transitions: bool = True
    ) -> Path:
        """
        Assemble video from images and audio.

        Args:
            images_dir: Directory containing image sequence
            audio_path: Path to audio file
            output_path: Where to save the video
            timing: Optional timing marks for sync
            add_transitions: Whether to add crossfade transitions

        Returns:
            Path to the assembled video
        """
        logger.info(f"Assembling video: {output_path}")

        # Get image files
        images = sorted(images_dir.glob("*.png")) + sorted(images_dir.glob("*.jpg"))
        if not images:
            raise ValueError(f"No images found in {images_dir}")

        # Get audio duration
        audio_duration = await self._get_audio_duration(audio_path)

        # Calculate timing if not provided
        if not timing:
            timing = self._calculate_timing(len(images), audio_duration)

        # Create video
        if add_transitions:
            await self._assemble_with_transitions(images, audio_path, output_path, timing)
        else:
            await self._assemble_simple(images, audio_path, output_path, timing)

        logger.info(f"Video assembled: {output_path}")
        return output_path

    async def _assemble_simple(
        self,
        images: list[Path],
        audio_path: Path,
        output_path: Path,
        timing: list[TimingMark]
    ):
        """Simple assembly without transitions."""

        # Create concat file
        concat_file = output_path.parent / "concat.txt"
        with open(concat_file, "w") as f:
            for i, (image, mark) in enumerate(zip(images, timing)):
                f.write(f"file '{image.absolute()}'\n")
                f.write(f"duration {mark.duration}\n")
            # Repeat last image for final frame
            f.write(f"file '{images[-1].absolute()}'\n")

        # FFmpeg command
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(audio_path),
            "-vf", f"scale={self.config.resolution[0]}:{self.config.resolution[1]}:force_original_aspect_ratio=decrease,pad={self.config.resolution[0]}:{self.config.resolution[1]}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", self.config.codec,
            "-crf", str(self.config.quality),
            "-c:a", self.config.audio_codec,
            "-shortest",
            str(output_path)
        ]

        await self._run_ffmpeg(cmd)
        concat_file.unlink()  # Cleanup

    async def _assemble_with_transitions(
        self,
        images: list[Path],
        audio_path: Path,
        output_path: Path,
        timing: list[TimingMark]
    ):
        """Assembly with crossfade transitions and Ken Burns effect."""

        # Build complex filter for transitions
        filter_parts = []
        inputs = []

        for i, (image, mark) in enumerate(zip(images, timing)):
            # Input with loop for duration
            inputs.extend(["-loop", "1", "-t", str(mark.duration + 0.5), "-i", str(image)])

            # Ken Burns effect (subtle zoom/pan)
            zoom = 1.0 + (0.05 * (i % 2))  # Alternate zoom in/out
            filter_parts.append(
                f"[{i}:v]scale=8000:-1,zoompan=z='min(zoom+0.0015,{zoom})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={int(mark.duration * self.config.fps)}:s={self.config.resolution[0]}x{self.config.resolution[1]}:fps={self.config.fps}[v{i}]"
            )

        # Add crossfade transitions
        if len(images) > 1:
            current = "v0"
            for i in range(1, len(images)):
                offset = sum(t.duration for t in timing[:i]) - 0.5
                next_label = f"cf{i}"
                filter_parts.append(
                    f"[{current}][v{i}]xfade=transition=fade:duration=0.5:offset={offset}[{next_label}]"
                )
                current = next_label
            final_video = f"[{current}]"
        else:
            final_video = "[v0]"

        # Build full command
        filter_complex = ";".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            *inputs,
            "-i", str(audio_path),
            "-filter_complex", filter_complex,
            "-map", final_video.strip("[]"),
            "-map", f"{len(images)}:a",
            "-c:v", self.config.codec,
            "-crf", str(self.config.quality),
            "-c:a", self.config.audio_codec,
            "-shortest",
            str(output_path)
        ]

        await self._run_ffmpeg(cmd)

    async def create_thumbnail(
        self,
        video_path: Path,
        output_path: Path,
        timestamp: float = 5.0
    ) -> Path:
        """Extract thumbnail from video."""
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(timestamp),
            "-i", str(video_path),
            "-vframes", "1",
            "-q:v", "2",
            str(output_path)
        ]
        await self._run_ffmpeg(cmd)
        return output_path

    async def add_watermark(
        self,
        video_path: Path,
        watermark_path: Path,
        output_path: Path,
        position: str = "bottomright"
    ) -> Path:
        """Add watermark to video."""
        positions = {
            "topleft": "10:10",
            "topright": "W-w-10:10",
            "bottomleft": "10:H-h-10",
            "bottomright": "W-w-10:H-h-10"
        }
        pos = positions.get(position, positions["bottomright"])

        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(watermark_path),
            "-filter_complex", f"[1:v]scale=150:-1[wm];[0:v][wm]overlay={pos}",
            "-c:a", "copy",
            str(output_path)
        ]
        await self._run_ffmpeg(cmd)
        return output_path

    async def _get_audio_duration(self, audio_path: Path) -> float:
        """Get audio file duration in seconds."""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(audio_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])

    def _calculate_timing(
        self,
        image_count: int,
        total_duration: float
    ) -> list[TimingMark]:
        """Calculate even timing for images."""
        duration_per_image = total_duration / image_count
        return [
            TimingMark(
                image_index=i,
                start_time=i * duration_per_image,
                duration=duration_per_image
            )
            for i in range(image_count)
        ]

    async def _run_ffmpeg(self, cmd: list[str]):
        """Run FFmpeg command asynchronously."""
        logger.debug(f"Running: {' '.join(cmd)}")

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            logger.error(f"FFmpeg error: {stderr.decode()}")
            raise RuntimeError(f"FFmpeg failed with code {process.returncode}")
