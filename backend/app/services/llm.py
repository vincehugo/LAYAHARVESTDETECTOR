import json
import logging
from pathlib import Path
from typing import TypedDict

import httpx

from ..config import Settings
from ..schemas import State, SummarySource, Veggie
from .knowledge import FACTS
from .verdict import Verdict

logger = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "farmer_summary.txt"
DISPLAY_NAMES = {"tomato": "Tomatoes", "chili": "Chilies", "pepper": "Bell peppers"}
SUMMARY_LIMIT = 400


class VegetableFacts(TypedDict):
    veggie: Veggie
    total: int
    ready: int
    not_ready: int
    damaged: int
    knowledge: list[str]


def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def ollama_client(settings: Settings, timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=settings.ollama_url, timeout=timeout, trust_env=False)


def structured_facts(verdict: Verdict) -> list[VegetableFacts]:
    facts = []
    for veggie, counts in sorted(verdict["per_veggie"].items()):
        states: list[State] = []
        if counts["damaged"]:
            states.append("damaged")
        if counts["ready"]:
            states.append("ripe")
        if counts["not_ready"]:
            states.append("unripe")
        facts.append(VegetableFacts(
            veggie=veggie,
            **counts,
            knowledge=[FACTS[(veggie, state)] for state in states],
        ))
    return facts


def template_summary(facts: list[VegetableFacts]) -> str:
    damaged = ", ".join(
        f"{DISPLAY_NAMES[fact['veggie']]}: {fact['damaged']} damaged"
        for fact in facts if fact["damaged"]
    )
    harvest = " ".join(
        f"{DISPLAY_NAMES[fact['veggie']]} — {fact['ready']} ready, {fact['not_ready']} should wait."
        for fact in facts if fact["ready"] or fact["not_ready"]
    )
    if damaged:
        advice = "Set damaged vegetables aside and do not sell them with the good ones."
        return f"{damaged}. {advice} {harvest}".rstrip()
    if len(facts) == 1 and len(facts[0]["knowledge"]) == 1:
        harvest += " " + facts[0]["knowledge"][0]
    return harvest


def cap_summary(text: str) -> str:
    if len(text) <= SUMMARY_LIMIT:
        return text
    prefix = text[:SUMMARY_LIMIT - 1]
    return (prefix.rsplit(maxsplit=1)[0] if " " in prefix else prefix).rstrip() + "…"


async def summarize(verdict: Verdict, settings: Settings) -> tuple[str, SummarySource]:
    if verdict["overall"] == "retake":
        return verdict["message"], "template"

    facts = structured_facts(verdict)
    fallback = template_summary(facts)
    prompt = settings._summary_prompt.format(
        language=settings.summary_language,
        overall=verdict["overall"],
        damaged_count=verdict["damaged_count"],
        facts=json.dumps(facts, ensure_ascii=False),
    )
    try:
        async with ollama_client(settings, settings.ollama_timeout) as client:
            response = await client.post("/api/generate", json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": settings.ollama_keep_alive,
                "options": {"temperature": 0.2, "num_predict": 120},
            })
            response.raise_for_status()
            data = response.json()
        summary = data.get("response") if isinstance(data, dict) else None
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Ollama returned an empty or invalid summary")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        logger.warning("Using template because Ollama summary failed: %s", error)
        return fallback, "template"
    return cap_summary(summary.strip()), "llm"


async def warm_up(settings: Settings) -> None:
    try:
        async with ollama_client(settings, settings.ollama_timeout) as client:
            response = await client.post("/api/generate", json={
                "model": settings.ollama_model,
                "stream": False,
                "keep_alive": settings.ollama_keep_alive,
            })
            response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        logger.debug("Ollama warm-up skipped: %s", error)


async def check_ollama(settings: Settings) -> tuple[bool, bool]:
    try:
        async with ollama_client(settings, 2) as client:
            response = await client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return False, False
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        return True, False
    available = any(
        settings.ollama_model in (model.get("name"), model.get("model"))
        for model in models if isinstance(model, dict)
    )
    return True, available
