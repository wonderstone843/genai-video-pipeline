#!/usr/bin/env python3
"""
Cost Tracking Utility

Tracks API costs across all providers for budget management.

Author: Joshua Penn
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import json
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CostEntry:
    """Single cost entry."""
    category: str
    amount: float
    provider: str
    timestamp: datetime = field(default_factory=datetime.now)
    details: Optional[str] = None


class CostTracker:
    """
    Track and analyze API costs.

    Features:
    - Per-category tracking
    - Provider breakdown
    - Budget alerts
    - Export to JSON
    """

    # Approximate costs per unit
    COST_ESTIMATES = {
        "openai": {
            "gpt-4o": 0.005,  # per 1K tokens
            "gpt-4o-mini": 0.00015,
            "dall-e-3": 0.04,  # per image
        },
        "anthropic": {
            "claude-3-opus": 0.015,
            "claude-3-sonnet": 0.003,
            "claude-3-haiku": 0.00025,
        },
        "elevenlabs": {
            "tts": 0.00003,  # per character
        },
        "replicate": {
            "imagen-4": 0.03,  # per image
            "flux": 0.003,
        },
        "google": {
            "gemini": 0.02,  # per image generation
        }
    }

    def __init__(self, budget_limit: Optional[float] = None):
        self.entries: list[CostEntry] = []
        self.budget_limit = budget_limit

    def add(
        self,
        category: str,
        amount: float,
        provider: str = "unknown",
        details: Optional[str] = None
    ):
        """Add a cost entry."""
        entry = CostEntry(
            category=category,
            amount=amount,
            provider=provider,
            details=details
        )
        self.entries.append(entry)

        total = self.get_total()
        logger.debug(f"Cost added: ${amount:.4f} ({category}). Total: ${total:.2f}")

        # Budget alert
        if self.budget_limit and total > self.budget_limit * 0.8:
            logger.warning(f"Approaching budget limit: ${total:.2f} / ${self.budget_limit:.2f}")

    def get_total(self) -> float:
        """Get total cost."""
        return sum(e.amount for e in self.entries)

    def get_by_category(self) -> dict[str, float]:
        """Get costs grouped by category."""
        by_category = {}
        for entry in self.entries:
            by_category[entry.category] = by_category.get(entry.category, 0) + entry.amount
        return by_category

    def get_by_provider(self) -> dict[str, float]:
        """Get costs grouped by provider."""
        by_provider = {}
        for entry in self.entries:
            by_provider[entry.provider] = by_provider.get(entry.provider, 0) + entry.amount
        return by_provider

    def get_summary(self) -> dict:
        """Get full cost summary."""
        return {
            "total": self.get_total(),
            "by_category": self.get_by_category(),
            "by_provider": self.get_by_provider(),
            "entry_count": len(self.entries),
            "budget_limit": self.budget_limit,
            "budget_remaining": (self.budget_limit - self.get_total()) if self.budget_limit else None
        }

    def export_json(self, path: Path):
        """Export cost data to JSON."""
        data = {
            "summary": self.get_summary(),
            "entries": [
                {
                    "category": e.category,
                    "amount": e.amount,
                    "provider": e.provider,
                    "timestamp": e.timestamp.isoformat(),
                    "details": e.details
                }
                for e in self.entries
            ]
        }
        path.write_text(json.dumps(data, indent=2))
        logger.info(f"Cost data exported to {path}")

    def print_summary(self):
        """Print formatted cost summary."""
        summary = self.get_summary()

        print("\n" + "=" * 50)
        print("COST SUMMARY")
        print("=" * 50)
        print(f"Total Cost: ${summary['total']:.2f}")

        if summary['budget_limit']:
            remaining = summary['budget_remaining']
            print(f"Budget: ${summary['budget_limit']:.2f} (${remaining:.2f} remaining)")

        print("\nBy Category:")
        for cat, cost in summary['by_category'].items():
            print(f"  {cat}: ${cost:.2f}")

        print("\nBy Provider:")
        for prov, cost in summary['by_provider'].items():
            print(f"  {prov}: ${cost:.2f}")

        print("=" * 50 + "\n")
