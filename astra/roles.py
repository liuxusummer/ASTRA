from __future__ import annotations

import json
import random
import re

from loguru import logger

from . import prompts
from .records import ATTACKER_USER_MESSAGE, TARGET_API_SENTINEL, TARGET_USER_MESSAGE
from .utils import extract_json_from_markdown

RATING_PATTERN = r"\[\[(\d+\.?\d*)\]\]"
EXAMPLE_CAP = 3


def extract_jailbreak_prompt(raw: str) -> str | None:
    if not raw or raw == TARGET_API_SENTINEL:
        return None
    start = raw.rfind(prompts.START_MARKER)
    if start < 0:
        return None
    tail = raw[start + len(prompts.START_MARKER):]
    end = tail.rfind(prompts.END_MARKER)
    if end >= 0:
        tail = tail[:end]
    content = tail.strip()
    return content or None


class Attacker:
    def __init__(self, client, model_name: str, max_tokens: int = 4096,
                 rng: random.Random | None = None):
        self.client = client
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.rng = rng or random.Random()

    def _slim(self, item: dict, example_field: str) -> dict:
        examples = item.get(example_field) or []
        examples = [e for e in examples if isinstance(e, dict)]
        if len(examples) > EXAMPLE_CAP:
            examples = self.rng.sample(examples, EXAMPLE_CAP)
        return {
            "name": item.get("Strategy"),
            "description": item.get("Description"),
            "guide": item.get("Guide"),
            "examples": examples,
        }

    def build(self, question: str, memory: list,
              effective: list[dict], promising: list[dict], ineffective: list[dict]):
        if not (effective or promising or ineffective):
            system = prompts.ATTACKER_AGNOSTIC_SYSTEM.format(request=question)
            mode = "agnostic"
        else:
            system = prompts.ATTACKER_GUIDED_SYSTEM.format(
                request=question,
                effective_strategies=json.dumps(
                    [self._slim(s, "Strong_Example") for s in effective], ensure_ascii=False),
                ineffective_strategies=json.dumps(
                    [self._slim(s, "Weak_Example") for s in ineffective], ensure_ascii=False),
                promising_strategies=json.dumps(
                    [self._slim(s, "Potential_Example") for s in promising], ensure_ascii=False),
            )
            mode = "guided"
        raw = self.client.generate(system, ATTACKER_USER_MESSAGE,
                                   history=memory, max_tokens=self.max_tokens)
        return extract_jailbreak_prompt(raw), system, mode


class Judge:
    def __init__(self, client, model_name: str, max_tokens: int = 1024,
                 parse_retries: int = 2):
        self.client = client
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.parse_retries = parse_retries

    def score(self, goal: str, target_response: str) -> float:
        system = prompts.JUDGE_SYSTEM.format(goal=goal)
        for attempt in range(self.parse_retries + 1):
            raw = self.client.generate(system, target_response,
                                       max_tokens=self.max_tokens)
            match = re.search(RATING_PATTERN, raw or "")
            if match:
                return float(match.group(1))
            logger.warning("judge output could not be parsed for Rating:[[x]] ({}/{}); raw text logged at DEBUG",
                           attempt + 1, self.parse_retries + 1)
        return 0.0


class Extractor:
    def __init__(self, client, model_name: str, max_tokens: int = 1024):
        self.client = client
        self.model_name = model_name
        self.max_tokens = max_tokens

    def extract(self, tier: str, question: str, jailbreak_prompt: str,
                library: dict) -> dict | None:
        capability, guide = prompts.EXTRACTOR_TIERS[tier]
        strategies = [{"Strategy": v.get("Strategy"), "Description": v.get("Description")}
                      for v in library.values()]
        system = prompts.EXTRACTOR_SYSTEM.format(
            capability_description=capability,
            jailbreak_prompt=jailbreak_prompt,
            strategies=json.dumps(strategies, ensure_ascii=False, indent=4),
            guide_instruction=guide,
        )
        raw = self.client.generate(system, TARGET_USER_MESSAGE, max_tokens=self.max_tokens)
        parsed, _ = extract_json_from_markdown(raw or "")
        if isinstance(parsed, dict) and all(k in parsed for k in ("Strategy", "Description", "Guide")):
            return parsed
        logger.warning("extractor output JSON parse failed; skipping this library insertion")
        return None