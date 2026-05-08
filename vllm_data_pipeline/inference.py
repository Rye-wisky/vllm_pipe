from __future__ import annotations

import asyncio
import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from hashlib import sha256

from .models import GeneratedResult, PromptJob, SamplingConfig, TaskConfig


class InferenceClient(ABC):
    @abstractmethod
    async def generate(self, job: PromptJob) -> GeneratedResult:
        raise NotImplementedError


class OpenAICompatibleVLLMClient(InferenceClient):
    def __init__(self, config: TaskConfig) -> None:
        self.config = config

    async def generate(self, job: PromptJob) -> GeneratedResult:
        raw_output = await asyncio.to_thread(self._request, job.prompt, self.config.sampling)
        return GeneratedResult(
            task_id=job.task_id,
            sample_id=job.sample_id,
            seed=job.seed,
            prompt=job.prompt,
            raw_output=raw_output,
            retry_count=job.retry_count,
        )

    def _request(self, prompt: str, sampling: SamplingConfig) -> str:
        endpoint = self.config.api_base.rstrip("/") + "/completions"
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"vLLM request failed: {exc}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"vLLM response has no choices: {body}")
        return str(choices[0].get("text", ""))


class CachedInferenceClient(InferenceClient):
    def __init__(self, client: InferenceClient, max_items: int = 2048) -> None:
        self.client = client
        self.max_items = max_items
        self.cache: OrderedDict[str, GeneratedResult] = OrderedDict()

    async def generate(self, job: PromptJob) -> GeneratedResult:
        key = self._cache_key(job)
        if key in self.cache:
            cached = self.cache.pop(key)
            self.cache[key] = cached
            return GeneratedResult(
                task_id=job.task_id,
                sample_id=job.sample_id,
                seed=job.seed,
                prompt=job.prompt,
                raw_output=cached.raw_output,
                retry_count=job.retry_count,
            )

        result = await self.client.generate(job)
        self.cache[key] = result
        if len(self.cache) > self.max_items:
            self.cache.popitem(last=False)
        return result

    @staticmethod
    def _cache_key(job: PromptJob) -> str:
        normalized_prompt = re.sub(r"\s+", " ", job.prompt).strip()
        return sha256(normalized_prompt.encode("utf-8")).hexdigest()


def create_inference_client(config: TaskConfig) -> InferenceClient:
    if config.backend in {"openai", "vllm"}:
        return CachedInferenceClient(OpenAICompatibleVLLMClient(config))
    raise ValueError(f"unsupported backend: {config.backend}")
