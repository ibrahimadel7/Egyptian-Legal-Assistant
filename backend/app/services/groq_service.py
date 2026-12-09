from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.prompts import (
    INTENT_CLASSIFIER_SYSTEM,
    SUMMARY_SYSTEM,
    ANSWER_SYSTEM,
    GENERAL_ANSWER_SYSTEM,
)

logger = logging.getLogger(__name__)


def _parse_json(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class Route(BaseModel):
    intent: Literal["conversation", "general", "legal"]
    query: str | None = None
    clarifying_question: str | None = None


class GroundedAnswer(BaseModel):
    answer: str
    source_ids: list[str]
    needs_clarification: bool
    clarifying_question: str | None = None


ANSWER_TOKENS = 1200


def answer_payload(question, summary, recent_messages, evidence_context):
    return json.dumps({
        "current_question": question,
        "conversation_summary": summary,
        "last_two_messages": recent_messages,
        "retrieved_legal_evidence": evidence_context,
    }, ensure_ascii=False)


class GroqService:
    def __init__(self) -> None:
        settings = get_settings()
        provider = settings.llm_provider.strip().lower()
        self.local_gemma4 = provider == "ollama" and settings.ollama_model.split(":")[0] == "gemma4"
        if provider == "ollama":
            self.client = OpenAI(
                max_retries=0,
                timeout=120,
                base_url=settings.ollama_base_url.rstrip("/"),
                api_key="ollama",
            )
            self.model = settings.ollama_model
        elif provider == "groq":
            if not settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file.")
            self.client = OpenAI(
                max_retries=0,
                timeout=120,
                base_url="https://api.groq.com/openai/v1",
                api_key=settings.groq_api_key,
            )
            self.model = settings.groq_model
        else:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")

    def _completion(self, messages: list[dict], max_tokens: int = 1200, json_mode: bool = True) -> str:
        options = dict(model=self.model, messages=messages, temperature=0.1, max_tokens=max_tokens)
        if self.local_gemma4:
            options["reasoning_effort"] = "none"
        try:
            try:
                response = self.client.chat.completions.create(
                    **options, **({"response_format": {"type": "json_object"}} if json_mode else {})
                )
            except BadRequestError as exc:
                detail = str(exc).lower()
                if not (json_mode and any(x in detail for x in ("response_format", "json mode", "json_object"))
                        and any(x in detail for x in ("unsupported", "not support", "not available"))):
                    raise
                response = self.client.chat.completions.create(**options)
        except APIConnectionError as exc:
            raise RuntimeError("Language model connection failed or timed out.") from exc
        except APIStatusError as exc:
            raise RuntimeError(f"Language model request failed (HTTP {exc.status_code}).") from exc
        return response.choices[0].message.content or ""

    def classify_intent(self, summary: str, recent_messages: list[dict], current_message: str) -> Route:
        # Prior generated citations and legal conclusions are not user-supplied search terms.
        user_turns = [m["content"] for m in recent_messages if m["role"] == "user"]
        payload = {"prior_user_questions": user_turns, "current_message": current_message,
                   "older_context": summary if not user_turns else ""}
        raw = self._completion([
            {"role": "system", "content": INTENT_CLASSIFIER_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ], max_tokens=256)
        try:
            return Route.model_validate(_parse_json(raw), strict=True)
        except (ValueError, TypeError) as exc:
            raise RuntimeError("Language model returned an invalid routing response.") from exc

    def summarize(self, old_summary: str, messages: list[dict]) -> str:
        if not messages:
            return old_summary
        payload = {"previous_summary": old_summary, "new_messages": messages}
        raw = self._completion([
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ], max_tokens=900, json_mode=False)
        return raw.strip() or old_summary

    def assess_and_answer(
        self, question: str, summary: str, recent_messages: list[dict], evidence_context: str,
    ) -> dict[str, Any]:
        payload = answer_payload(question, summary, recent_messages, evidence_context)
        raw = self._completion([
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": payload},
        ], max_tokens=ANSWER_TOKENS)
        try:
            result = GroundedAnswer.model_validate(_parse_json(raw), strict=True)
            if not result.answer.strip() or (result.needs_clarification and not (result.clarifying_question or "").strip()):
                raise ValueError("Missing answer or clarification")
            return result.model_dump()
        except (ValueError, TypeError) as exc:
            raise RuntimeError("Language model returned an invalid grounded answer.") from exc

    def answer_without_evidence(
        self,
        question: str,
        summary: str,
        recent_messages: list[dict],
    ) -> str:
        payload = {
            "current_question": question,
            "conversation_summary": summary,
            "last_two_messages": recent_messages,
        }
        answer = self._completion([
            {"role": "system", "content": GENERAL_ANSWER_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ], max_tokens=1200, json_mode=False).strip()
        if not answer:
            raise RuntimeError("The language model returned an empty answer.")
        return answer
