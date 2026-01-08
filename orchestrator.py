#!/usr/bin/env python3
"""
GenAI Video Production Pipeline Orchestrator

Coordinates multiple AI APIs to produce complete video content from text prompts.
Handles script generation, image synthesis, voice production, and video assembly.

Author: Joshua Penn
"""

import os
import asyncio
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

from modules.script_generator import ScriptGenerator
from modules.image_generator import ImageGenerator
from modules.voice_synthesizer import VoiceSynthesizer
from modules.video_assembler import VideoAssembler
from utils.api_client import APIClient
from utils.cost_tracker import CostTracker

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ProjectConfig:
    """Configuration for a video production project."""
    title: str
    style: str = "cinematic"
    output_dir: Path = Path("./output")
    image_count: int = 60
    voice_id: str = "narrator"
    video_duration: int = 300  # seconds


@dataclass
class PipelineResult:
    """Results from pipeline execution."""
    success: bool
    script_path: Optional[Path] = None
    images_dir: Optional[Path] = None
    audio_path: Optional[Path] = None
    video_path: Optional[Path] = None
    total_cost: float = 0.0
    error: Optional[str] = None


class ProductionPipeline:
    """
    End-to-end video production pipeline.

    Orchestrates multiple AI APIs with:
    - Automatic retry logic for transient failures
    - Rate limiting to avoid API throttling
    - Cost tracking across all providers
    - Fallback providers for reliability
    """

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.api_client = APIClient()
        self.cost_tracker = CostTracker()

        # Initialize modules
        self.script_gen = ScriptGenerator(self.api_client)
        self.image_gen = ImageGenerator(self.api_client)
        self.voice_synth = VoiceSynthesizer(self.api_client)
        self.video_asm = VideoAssembler()

        # Create output directories
        self.output_dir = config.output_dir / config.title.replace(" ", "_")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def run(self) -> PipelineResult:
        """Execute the full production pipeline."""
        logger.info(f"Starting production: {self.config.title}")

        try:
            # Step 1: Generate script
            logger.info("Step 1/4: Generating script...")
            script = await self.script_gen.generate(
                topic=self.config.title,
                style=self.config.style,
                target_duration=self.config.video_duration
            )
            script_path = self.output_dir / "script.txt"
            script_path.write_text(script.content)
            self.cost_tracker.add("script", script.cost)

            # Step 2: Generate images
            logger.info(f"Step 2/4: Generating {self.config.image_count} images...")
            images_dir = self.output_dir / "images"
            images_dir.mkdir(exist_ok=True)

            image_results = await self.image_gen.generate_batch(
                prompts=script.image_prompts,
                output_dir=images_dir,
                style=self.config.style,
                reference_image=script.character_reference  # For consistency
            )
            self.cost_tracker.add("images", image_results.total_cost)

            # Step 3: Generate voiceover
            logger.info("Step 3/4: Synthesizing voiceover...")
            audio_path = self.output_dir / "voiceover.mp3"
            voice_result = await self.voice_synth.synthesize(
                text=script.narration,
                voice_id=self.config.voice_id,
                output_path=audio_path
            )
            self.cost_tracker.add("voice", voice_result.cost)

            # Step 4: Assemble video
            logger.info("Step 4/4: Assembling final video...")
            video_path = self.output_dir / f"{self.config.title}.mp4"
            await self.video_asm.assemble(
                images_dir=images_dir,
                audio_path=audio_path,
                output_path=video_path,
                timing=script.timing_marks
            )

            total_cost = self.cost_tracker.get_total()
            logger.info(f"Production complete! Total cost: ${total_cost:.2f}")

            return PipelineResult(
                success=True,
                script_path=script_path,
                images_dir=images_dir,
                audio_path=audio_path,
                video_path=video_path,
                total_cost=total_cost
            )

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return PipelineResult(success=False, error=str(e))

    async def run_images_only(self, prompts: list[str]) -> Path:
        """Generate images without full pipeline."""
        images_dir = self.output_dir / "images"
        images_dir.mkdir(exist_ok=True)

        await self.image_gen.generate_batch(
            prompts=prompts,
            output_dir=images_dir,
            style=self.config.style
        )
        return images_dir

    async def run_voice_only(self, script_path: Path) -> Path:
        """Generate voiceover from existing script."""
        text = script_path.read_text()
        audio_path = self.output_dir / "voiceover.mp3"

        await self.voice_synth.synthesize(
            text=text,
            voice_id=self.config.voice_id,
            output_path=audio_path
        )
        return audio_path


async def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="GenAI Video Production Pipeline")
    parser.add_argument("--project", required=True, help="Project title")
    parser.add_argument("--style", default="cinematic", help="Visual style")
    parser.add_argument("--images", type=int, default=60, help="Number of images")
    parser.add_argument("--output", default="./output", help="Output directory")
    args = parser.parse_args()

    config = ProjectConfig(
        title=args.project,
        style=args.style,
        image_count=args.images,
        output_dir=Path(args.output)
    )

    pipeline = ProductionPipeline(config)
    result = await pipeline.run()

    if result.success:
        print(f"\nVideo saved: {result.video_path}")
        print(f"Total cost: ${result.total_cost:.2f}")
    else:
        print(f"\nPipeline failed: {result.error}")
        exit(1)


if __name__ == "__main__":
    asyncio.run(main())
