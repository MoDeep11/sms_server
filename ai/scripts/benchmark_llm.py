#!/usr/bin/env python3
"""Run credentialed OpenAI gloss benchmarks and write a JSON result."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

AI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_DIR / "src"))

from app.interfaces import GlossToken, RequestContext, SignHypothesis, TranslationMode  # noqa: E402
from app.interfaces import AiModuleError  # noqa: E402
from app.llm_service.sentence import OpenAISentenceGenerator  # noqa: E402
from app.llm_service.settings import OpenAISettings  # noqa: E402


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(round((len(ordered) - 1) * fraction), len(ordered) - 1)]


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required; benchmark not run")
    samples = [
        json.loads(line)
        for line in (AI_DIR / "benchmarks/glosses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    settings = OpenAISettings.from_env()
    generator = OpenAISentenceGenerator(
        api_key=settings.api_key,
        model=settings.model,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
    )
    results = []
    success_latencies = []
    for index, sample in enumerate(samples, 1):
        tokens = tuple(GlossToken(gloss, position, position) for position, gloss in enumerate(sample["glosses"], 1))
        hypothesis = SignHypothesis(index, tokens, is_question=sample["is_question"])
        ctx = RequestContext("benchmark", f"sample-{index}", TranslationMode.SIGN_TO_SPEECH)
        started = time.perf_counter()
        try:
            output = generator.compose(ctx, hypothesis, sample.get("domain_context"))
        except AiModuleError as exc:
            results.append({**sample, "error_code": exc.code})
            continue
        latency_ms = (time.perf_counter() - started) * 1000
        success_latencies.append(latency_ms)
        results.append({**sample, "output": output.text, "latency_ms": latency_ms})

    report = {
        "model": generator.model,
        "success_count": len(success_latencies),
        "failure_count": len(results) - len(success_latencies),
        "latency_ms": (
            {
                "mean": statistics.mean(success_latencies),
                "p50": percentile(success_latencies, 0.50),
                "p95": percentile(success_latencies, 0.95),
            }
            if success_latencies
            else None
        ),
        "samples": results,
        "note": "Token usage is emitted in application logs by the generator.",
    }
    output_dir = AI_DIR / "benchmarks/results"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "llm.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
