"""Schema-enforced structured JSON output helper with validation retry loops.

`generate_structured()` asks the configured `LLMClient` for a JSON response
conforming to a target Pydantic v2 model's JSON schema, safely strips markdown
code fences (or extracts the outermost JSON object/array), validates the parsed
payload with `response_model.model_validate_json()`, and feeds exact validation
errors back to the model up to `max_retries` times before raising
`StructuredOutputError`.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.core.schemas import LLMMessage, LLMRequest, LLMResponse, ModelTier
from app.llm.base import LLMClient

TModel = TypeVar("TModel", bound=BaseModel)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class StructuredOutputError(RuntimeError):
    """Raised when an LLM fails to produce schema-valid JSON within retry limits."""

    def __init__(self, message: str, *, attempts: int, last_output: str, last_error: str) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_output = last_output
        self.last_error = last_error


def strip_code_fences(raw_text: str) -> str:
    """Extract raw JSON text from markdown fenced blocks or surrounding prose."""
    text = raw_text.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()

    # Check if there is a fenced block embedded inside prose
    embedded = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL | re.IGNORECASE)
    if embedded:
        return embedded.group(1).strip()

    # Fall back to slicing between outermost braces or brackets if prose wraps JSON
    if not (text.startswith("{") or text.startswith("[")):
        obj_start = text.find("{")
        obj_end = text.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            return text[obj_start : obj_end + 1].strip()
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        if arr_start != -1 and arr_end > arr_start:
            return text[arr_start : arr_end + 1].strip()

    return text


def _build_schema_instruction(response_model: type[BaseModel]) -> str:
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    return (
        "You must respond with ONLY a single valid JSON object matching the JSON Schema below. "
        "Do not include markdown code fences, comments, or extra prose.\n\n"
        f"JSON Schema:\n{schema_json}"
    )


async def generate_structured(
    client: LLMClient,
    *,
    response_model: type[TModel],
    messages: list[LLMMessage],
    tier: ModelTier = ModelTier.SMALL,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 3,
    model_override: str | None = None,
) -> tuple[TModel, LLMResponse]:
    """Generate and validate a Pydantic v2 instance from an LLM call.

    Returns `(validated_instance, final_llm_response)`.
    Total attempts performed is at most `max_retries + 1` (initial call plus retries).
    """
    schema_instruction = _build_schema_instruction(response_model)
    conversation: list[LLMMessage] = [
        LLMMessage(role="system", content=schema_instruction),
        *messages,
    ]

    last_output = ""
    last_error = ""
    total_attempts = max(max_retries, 0) + 1

    for attempt in range(1, total_attempts + 1):
        request = LLMRequest(
            tier=tier,
            messages=conversation,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            model_override=model_override,
        )
        response = await client.generate(request)
        last_output = response.content
        cleaned = strip_code_fences(response.content)

        try:
            parsed = response_model.model_validate_json(cleaned)
            return parsed, response
        except ValidationError as exc:
            last_error = exc.json(include_url=False)
        except Exception as exc:
            last_error = str(exc)

        if attempt < total_attempts:
            conversation.append(LLMMessage(role="assistant", content=response.content))
            conversation.append(
                LLMMessage(
                    role="user",
                    content=(
                        "Your previous output failed JSON/schema validation with the following error:\n"
                        f"{last_error}\n\n"
                        "Return ONLY a corrected JSON object matching the schema exactly."
                    ),
                )
            )

    raise StructuredOutputError(
        f"Failed to produce valid {response_model.__name__} after {total_attempts} attempts: {last_error}",
        attempts=total_attempts,
        last_output=last_output,
        last_error=last_error,
    )
