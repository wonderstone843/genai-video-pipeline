#!/usr/bin/env python3
"""
Unified API Client

Provides a consistent interface for all AI API providers with:
- Automatic retry logic
- Rate limiting
- Error handling
- Cost tracking

Author: Joshua Penn
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional
from functools import wraps

logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Rate limiting configuration."""
    requests_per_minute: int = 60
    tokens_per_minute: int = 100000
    concurrent_requests: int = 5


@dataclass
class RetryConfig:
    """Retry configuration."""
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, config: RateLimitConfig):
        self.config = config
        self.tokens = config.requests_per_minute
        self.last_update = time.time()
        self.lock = asyncio.Lock()

    async def acquire(self):
        """Acquire a token, waiting if necessary."""
        async with self.lock:
            now = time.time()
            elapsed = now - self.last_update

            # Refill tokens based on time elapsed
            self.tokens = min(
                self.config.requests_per_minute,
                self.tokens + elapsed * (self.config.requests_per_minute / 60)
            )
            self.last_update = now

            if self.tokens < 1:
                wait_time = (1 - self.tokens) * (60 / self.config.requests_per_minute)
                logger.debug(f"Rate limited, waiting {wait_time:.2f}s")
                await asyncio.sleep(wait_time)
                self.tokens = 1

            self.tokens -= 1


def with_retry(config: Optional[RetryConfig] = None):
    """Decorator for automatic retry with exponential backoff."""
    config = config or RetryConfig()

    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None

            for attempt in range(config.max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    delay = min(
                        config.base_delay * (config.exponential_base ** attempt),
                        config.max_delay
                    )
                    logger.warning(
                        f"Attempt {attempt + 1}/{config.max_retries} failed: {e}. "
                        f"Retrying in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)

            raise last_exception

        return wrapper
    return decorator


class APIClient:
    """
    Unified client for multiple AI API providers.

    Features:
    - Consistent interface across providers
    - Automatic rate limiting
    - Retry logic with exponential backoff
    - Request/response logging
    """

    def __init__(
        self,
        rate_limit_config: Optional[RateLimitConfig] = None,
        retry_config: Optional[RetryConfig] = None
    ):
        self.rate_limiter = RateLimiter(rate_limit_config or RateLimitConfig())
        self.retry_config = retry_config or RetryConfig()
        self.request_count = 0
        self.total_cost = 0.0

    async def request(
        self,
        provider: str,
        method: str,
        **kwargs
    ) -> Any:
        """
        Make an API request with rate limiting and retries.

        Args:
            provider: API provider name
            method: API method to call
            **kwargs: Method-specific arguments

        Returns:
            API response
        """
        await self.rate_limiter.acquire()
        self.request_count += 1

        logger.debug(f"API request #{self.request_count}: {provider}.{method}")

        # Route to appropriate provider
        if provider == "openai":
            return await self._openai_request(method, **kwargs)
        elif provider == "anthropic":
            return await self._anthropic_request(method, **kwargs)
        elif provider == "elevenlabs":
            return await self._elevenlabs_request(method, **kwargs)
        elif provider == "replicate":
            return await self._replicate_request(method, **kwargs)
        elif provider == "google":
            return await self._google_request(method, **kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @with_retry()
    async def _openai_request(self, method: str, **kwargs) -> Any:
        """Make OpenAI API request."""
        import openai
        client = openai.OpenAI()

        if method == "chat":
            return client.chat.completions.create(**kwargs)
        elif method == "images":
            return client.images.generate(**kwargs)
        else:
            raise ValueError(f"Unknown OpenAI method: {method}")

    @with_retry()
    async def _anthropic_request(self, method: str, **kwargs) -> Any:
        """Make Anthropic API request."""
        from anthropic import Anthropic
        client = Anthropic()

        if method == "messages":
            return client.messages.create(**kwargs)
        else:
            raise ValueError(f"Unknown Anthropic method: {method}")

    @with_retry()
    async def _elevenlabs_request(self, method: str, **kwargs) -> Any:
        """Make ElevenLabs API request."""
        from elevenlabs import ElevenLabs
        client = ElevenLabs()

        if method == "tts":
            return client.text_to_speech.convert(**kwargs)
        else:
            raise ValueError(f"Unknown ElevenLabs method: {method}")

    @with_retry()
    async def _replicate_request(self, method: str, **kwargs) -> Any:
        """Make Replicate API request."""
        import replicate

        if method == "run":
            return replicate.run(**kwargs)
        else:
            raise ValueError(f"Unknown Replicate method: {method}")

    @with_retry()
    async def _google_request(self, method: str, **kwargs) -> Any:
        """Make Google GenAI API request."""
        from google import genai
        client = genai.Client()

        if method == "generate":
            return client.models.generate_content(**kwargs)
        else:
            raise ValueError(f"Unknown Google method: {method}")

    def get_stats(self) -> dict:
        """Get API usage statistics."""
        return {
            "total_requests": self.request_count,
            "total_cost": self.total_cost
        }
