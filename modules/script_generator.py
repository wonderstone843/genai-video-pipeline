#!/usr/bin/env python3
"""
Script Generation Module

LLM-powered script generation with structured output.
Produces narration, image prompts, and timing marks.

Author: Joshua Penn
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path

import openai
from anthropic import Anthropic

logger = logging.getLogger(__name__)


@dataclass
class Script:
    """Generated script with all components."""
    content: str
    narration: str
    image_prompts: list[str]
    timing_marks: list[dict]
    character_reference: Path | None = None
    cost: float = 0.0


@dataclass
class ScriptConfig:
    """Configuration for script generation."""
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4000
    style: str = "documentary"


class ScriptGenerator:
    """
    Production script generator using LLMs.

    Features:
    - Multi-provider support (OpenAI, Anthropic)
    - Structured output with image prompts
    - Style-aware generation
    - Character consistency instructions
    """

    SYSTEM_PROMPTS = {
        "documentary": """You are an expert documentary scriptwriter. Create engaging,
        informative scripts that tell compelling stories. Include vivid scene descriptions
        that can be turned into image prompts. Structure the script with clear segments
        for narration and visuals.""",

        "cinematic": """You are a cinematic storyteller. Create dramatic, visually-rich
        scripts with strong narrative hooks. Each scene should be visually striking and
        emotionally engaging. Think like a film director.""",

        "educational": """You are an educational content creator. Create clear, engaging
        scripts that explain complex topics simply. Use analogies and visual examples.
        Structure content for maximum retention.""",

        "entertainment": """You are an entertainment content creator. Create fun, engaging
        scripts that captivate audiences. Use humor, drama, and surprise. Keep the energy
        high and the pacing tight."""
    }

    def __init__(self, api_client):
        self.api_client = api_client
        self.openai_client = openai.OpenAI()
        self.anthropic_client = Anthropic()

    async def generate(
        self,
        topic: str,
        style: str = "documentary",
        target_duration: int = 300,
        character_description: str | None = None,
        provider: str = "openai"
    ) -> Script:
        """
        Generate a complete script.

        Args:
            topic: Main topic or title
            style: Script style (documentary, cinematic, etc.)
            target_duration: Target video duration in seconds
            character_description: Optional character for consistency
            provider: LLM provider to use

        Returns:
            Script with narration, image prompts, and timing
        """
        logger.info(f"Generating script for: {topic}")

        # Calculate target lengths
        words_per_minute = 150
        target_words = int((target_duration / 60) * words_per_minute)
        target_images = target_duration // 5  # One image per 5 seconds

        prompt = self._build_prompt(
            topic, style, target_words, target_images, character_description
        )

        if provider == "anthropic":
            response = await self._generate_anthropic(prompt, style)
        else:
            response = await self._generate_openai(prompt, style)

        # Parse structured response
        script = self._parse_response(response)

        logger.info(f"Script generated: {len(script.narration)} chars, {len(script.image_prompts)} images")
        return script

    def _build_prompt(
        self,
        topic: str,
        style: str,
        target_words: int,
        target_images: int,
        character_description: str | None
    ) -> str:
        """Build the generation prompt."""

        prompt = f"""Create a {style} script about: {topic}

Requirements:
- Target length: approximately {target_words} words
- Generate exactly {target_images} image prompts
- Each image prompt should be detailed and visually specific

Output Format (use exactly this structure):

=== NARRATION ===
[Full narration text here, written for voice-over]

=== IMAGE PROMPTS ===
1. [Detailed image prompt for scene 1]
2. [Detailed image prompt for scene 2]
... (continue for all {target_images} images)

=== TIMING ===
[List each image number and its duration in seconds]
1: 5s
2: 5s
...
"""

        if character_description:
            prompt += f"""
=== CHARACTER CONSISTENCY ===
The following character appears throughout:
{character_description}

IMPORTANT: Include this character description in relevant image prompts to maintain consistency.
"""

        return prompt

    async def _generate_openai(self, prompt: str, style: str) -> str:
        """Generate using OpenAI."""
        system = self.SYSTEM_PROMPTS.get(style, self.SYSTEM_PROMPTS["documentary"])

        response = self.openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=4000
        )

        return response.choices[0].message.content

    async def _generate_anthropic(self, prompt: str, style: str) -> str:
        """Generate using Anthropic Claude."""
        system = self.SYSTEM_PROMPTS.get(style, self.SYSTEM_PROMPTS["documentary"])

        response = self.anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4000,
            system=system,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response.content[0].text

    def _parse_response(self, response: str) -> Script:
        """Parse the structured response into a Script object."""

        # Extract narration
        narration = ""
        if "=== NARRATION ===" in response:
            start = response.index("=== NARRATION ===") + len("=== NARRATION ===")
            end = response.index("=== IMAGE PROMPTS ===") if "=== IMAGE PROMPTS ===" in response else len(response)
            narration = response[start:end].strip()

        # Extract image prompts
        image_prompts = []
        if "=== IMAGE PROMPTS ===" in response:
            start = response.index("=== IMAGE PROMPTS ===") + len("=== IMAGE PROMPTS ===")
            end = response.index("=== TIMING ===") if "=== TIMING ===" in response else len(response)
            prompts_section = response[start:end].strip()

            import re
            matches = re.findall(r'\d+\.\s*(.+?)(?=\n\d+\.|$)', prompts_section, re.DOTALL)
            image_prompts = [m.strip() for m in matches]

        # Extract timing
        timing_marks = []
        if "=== TIMING ===" in response:
            start = response.index("=== TIMING ===") + len("=== TIMING ===")
            timing_section = response[start:].strip()

            import re
            matches = re.findall(r'(\d+):\s*(\d+)s?', timing_section)
            timing_marks = [
                {"image_index": int(m[0]) - 1, "duration": int(m[1])}
                for m in matches
            ]

        return Script(
            content=response,
            narration=narration,
            image_prompts=image_prompts,
            timing_marks=timing_marks,
            cost=0.05  # Approximate
        )
