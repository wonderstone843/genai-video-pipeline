# GenAI Video Production Pipeline

End-to-end generative AI pipeline that transforms text prompts into finished video content. Built for production reliability with multi-API orchestration, retry logic, and cost optimization.

## What This Does

```
Text Prompt → Script Generation → Image Synthesis → Voice Production → Video Assembly → Final Output
```

**No manual intervention.** Fully automated pipeline processing 60+ images and 15+ voice segments per project.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                              │
│                    (orchestrator.py)                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   SCRIPT     │  │    IMAGE     │  │    VOICE     │          │
│  │  GENERATOR   │──│  GENERATOR   │──│  SYNTHESIZER │          │
│  │  (OpenAI)    │  │ (Gemini/     │  │ (ElevenLabs) │          │
│  │              │  │  Imagen 4)   │  │              │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│         │                 │                 │                   │
│         ▼                 ▼                 ▼                   │
│  ┌──────────────────────────────────────────────────┐          │
│  │              VIDEO ASSEMBLER                      │          │
│  │         (FFmpeg + Sora 2 / Veo 2)                │          │
│  └──────────────────────────────────────────────────┘          │
│                           │                                     │
│                           ▼                                     │
│                    [Final Video]                                │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Features

- **Multi-API Orchestration**: Coordinates 5+ APIs (OpenAI, Google GenAI, ElevenLabs, Replicate, Vertex AI)
- **Character Consistency**: Reference-based image generation maintains visual identity across 100+ outputs
- **Production Reliability**: Retry logic, rate limiting, and multi-provider fallbacks
- **Batch Processing**: Handles 60+ images and 15+ voice segments per project
- **Cost Optimization**: Smart API routing reduces production costs by 80%

## Tech Stack

| Component | Technology |
|-----------|------------|
| Script Generation | OpenAI GPT-4 / Claude |
| Image Generation | Google Gemini Imagen / Nano Banana Pro |
| Voice Synthesis | ElevenLabs |
| Video Generation | Sora 2 / Veo 2 |
| Video Processing | FFmpeg |
| Language | Python 3.11+ |

## Installation

```bash
git clone https://github.com/wonderstone843/genai-video-pipeline.git
cd genai-video-pipeline
pip install -r requirements.txt
cp .env.example .env  # Add your API keys
```

## Usage

### Full Pipeline
```bash
python orchestrator.py --project "Episode Title" --style cinematic
```

### Individual Modules
```bash
# Generate images only
python modules/image_generator.py --prompt "scene description" --count 10

# Generate voiceover
python modules/voice_synthesizer.py --script script.txt --voice narrator

# Assemble video
python modules/video_assembler.py --images ./frames --audio ./voice.mp3
```

## Project Structure

```
genai-video-pipeline/
├── orchestrator.py           # Main pipeline coordinator
├── modules/
│   ├── script_generator.py   # LLM-powered script creation
│   ├── image_generator.py    # Multi-provider image synthesis
│   ├── voice_synthesizer.py  # ElevenLabs voice production
│   └── video_assembler.py    # FFmpeg video assembly
├── utils/
│   ├── api_client.py         # Unified API interface with retries
│   ├── rate_limiter.py       # Smart rate limiting
│   └── cost_tracker.py       # API cost monitoring
├── config/
│   └── providers.yaml        # API provider configuration
└── requirements.txt
```

## Production Stats

- **44 projects shipped**
- **9,400+ audience** built on AI-generated content
- **80% reduction** in production time vs manual workflow
- **100+ assets** per project with character consistency

## Author

**Joshua Penn**
Oracle Cloud Infrastructure Generative AI Professional
[LinkedIn](https://linkedin.com/in/joshua-penn-019418154)

## License

MIT
