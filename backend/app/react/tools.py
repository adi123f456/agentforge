"""Typed tool registry and safe built-in tools for the AgentForge ReAct agent.

Provides an explicit allowlist-enforced `ToolRegistry` with JSON Schema
parameter generation, strict argument validation, per-call async timeouts, and
structured error reporting so tool failures never crash the agent loop.

Built-in tools:
- `web_search`: DuckDuckGo Instant Answer API client over async `httpx`.
- `calculator`: Safe AST-based math evaluator (no `eval()` / `exec()`).
- `db_read`: Strictly read-only, `user_id`-scoped table reader over `get_db()`.
- `rag_search`: Hybrid keyword + vector search over `chunks` scoped to `user_id`
  without cross-importing unmerged Stage 1 packages.
- `send_email_draft`: Example risky tool marked `requires_approval=True` so the
  ReAct loop pauses for Human-in-the-Loop review via the `approvals` table.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import math
import operator
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus
from uuid import uuid4

import httpx

from app.core.config import get_settings
from app.core.database import DatabaseBackend, get_db
from app.core.schemas import ToolCallRecord, ToolDefinition, ToolParameter

# Explicit tool allowlist — callers may only narrow this set via `enabled_tools`.
DEFAULT_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "calculator",
        "db_read",
        "rag_search",
        "send_email_draft",
    }
)

# Strictly read-only user-scoped tables permitted for `db_read`.
READABLE_TABLES: frozenset[str] = frozenset(
    {
        "documents",
        "conversations",
        "memories",
        "approvals",
        "traces",
        "eval_runs",
        "automations",
        "automation_runs",
        "leads",
    }
)

_SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "webhook_secret",
        "embedding",
        "password",
        "password_hash",
        "secret",
        "api_key",
        "access_token",
        "refresh_token",
    }
)

_FILTER_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,48}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_EMAIL_RE = re.compile(r"^[^@\s\r\n]+@[^@\s\r\n]+\.[^@\s\r\n]+$")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# Safe AST calculator configuration.
_MAX_EXPR_LENGTH = 500
_MAX_AST_NODES = 100
_MAX_EXPONENT = 1000
_MAX_MAGNITUDE = 1e150

_SAFE_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_pow(base: float, exp: float) -> float:
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds safe limit (+/-{_MAX_EXPONENT}).")
    if abs(base) > _MAX_MAGNITUDE and exp > 1:
        raise ValueError("Exponentiation operand exceeds safe numeric limit.")
    result = operator.pow(base, exp)
    if isinstance(result, complex):
        raise ValueError("Complex numeric results are not supported.")
    if math.isinf(result) or math.isnan(result):
        raise ValueError("Calculation resulted in an invalid numeric value (inf/nan).")
    if abs(result) > _MAX_MAGNITUDE:
        raise ValueError("Calculation result exceeds safe numeric limit.")
    return result


_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": _safe_pow,
}


def _eval_ast_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Disallowed literal type: {type(node.value).__name__}.")
        if math.isnan(node.value) or math.isinf(node.value):
            raise ValueError("Non-finite literals are not permitted.")
        if abs(node.value) > _MAX_MAGNITUDE:
            raise ValueError("Numeric literal exceeds safe limit.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown or disallowed symbol: {node.id!r}.")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        op_fn = _SAFE_BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        result = op_fn(left, right)
        if isinstance(result, (int, float)) and (
            math.isnan(result) or math.isinf(result) or abs(result) > _MAX_MAGNITUDE
        ):
            raise ValueError("Calculation result exceeds safe numeric limits.")
        return result

    if isinstance(node, ast.UnaryOp):
        unary_fn = _SAFE_UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}.")
        return unary_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct allowlisted math function calls are permitted.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        fn = _SAFE_FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function {node.func.id!r} is not in the calculator allowlist.")
        args = [_eval_ast_node(arg) for arg in node.args]
        if node.func.id == "exp" and args and abs(args[0]) > 700:
            raise ValueError("Argument to exp() exceeds safe numeric range.")
        if node.func.id in {"log", "log10"} and args and args[0] <= 0:
            raise ValueError("Logarithm input must be strictly positive.")
        if node.func.id == "sqrt" and args and args[0] < 0:
            raise ValueError("Square root input must be non-negative.")
        if node.func.id == "round" and len(args) > 2:
            raise ValueError("round() accepts at most 2 arguments.")
        if node.func.id == "round" and len(args) == 2 and not isinstance(args[1], int):
            raise ValueError("round() precision must be an integer.")
        if not args:
            raise ValueError(f"Function {node.func.id!r} requires at least one argument.")
        result = fn(*args)
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError("Function returned an unsupported result type.")
        if math.isnan(result) or math.isinf(result) or abs(result) > _MAX_MAGNITUDE:
            raise ValueError("Calculation result exceeds safe numeric limits.")
        return result

    raise ValueError(f"Disallowed expression syntax: {type(node).__name__}.")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression via Python's AST without `eval()`."""
    cleaned = _CONTROL_CHAR_RE.sub(" ", expression).strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty.")
    if len(cleaned) > _MAX_EXPR_LENGTH:
        raise ValueError(f"Expression exceeds maximum length of {_MAX_EXPR_LENGTH} characters.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"Expression is too complex ({node_count} AST nodes).")

    value = _eval_ast_node(tree)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        display_value: int | float = int(value)
    elif isinstance(value, float):
        display_value = round(value, 10)
    else:
        display_value = value

    return {
        "expression": cleaned,
        "result": display_value,
    }


def _sanitize_query(raw: str, max_length: int = 300) -> str:
    collapsed = " ".join(_CONTROL_CHAR_RE.sub(" ", raw).split())
    return collapsed[:max_length]


def _deterministic_embedding(text: str, dim: int | None = None) -> list[float]:
    """Generate a lightweight normalized hash embedding for standalone vector lookup."""
    target_dim = dim or get_settings().EMBEDDING_DIM
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return [0.0] * target_dim

    vec = [0.0] * target_dim
    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % target_dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def _strip_sensitive_fields(record: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in record.items():
        if key.lower() in _SENSITIVE_FIELD_NAMES:
            continue
        if isinstance(value, dict):
            cleaned[key] = _strip_sensitive_fields(value)
        elif isinstance(value, list) and len(value) > 40:
            cleaned[key] = value[:40]
        else:
            cleaned[key] = value
    return cleaned


def tool_to_json_schema(definition: ToolDefinition) -> dict[str, Any]:
    """Convert a `ToolDefinition` into a standard JSON Schema tool descriptor."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param in definition.parameters:
        prop: dict[str, Any] = {
            "type": param.type,
            "description": param.description,
        }
        if param.enum is not None:
            prop["enum"] = list(param.enum)
        if param.default is not None:
            prop["default"] = param.default
        properties[param.name] = prop
        if param.required:
            required.append(param.name)

    return {
        "name": definition.name,
        "description": definition.description,
        "category": definition.category,
        "requires_approval": definition.requires_approval,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


def _check_json_type(expected: str, value: Any) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    return False


def validate_tool_arguments(definition: ToolDefinition, raw_args: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize tool arguments against `ToolDefinition` parameters."""
    if not isinstance(raw_args, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    param_map = {p.name: p for p in definition.parameters}
    unknown = set(raw_args.keys()) - set(param_map.keys())
    if unknown:
        raise ValueError(
            f"Unknown argument(s) for tool {definition.name!r}: {sorted(unknown)}."
        )

    validated: dict[str, Any] = {}
    for param in definition.parameters:
        if param.name not in raw_args or raw_args[param.name] is None:
            if param.required:
                raise ValueError(
                    f"Missing required argument {param.name!r} for tool {definition.name!r}."
                )
            if param.default is not None:
                validated[param.name] = param.default
            continue

        value = raw_args[param.name]
        if not _check_json_type(param.type, value):
            raise ValueError(
                f"Argument {param.name!r} for tool {definition.name!r} must be of type {param.type!r}."
            )
        if param.enum is not None and value not in param.enum:
            raise ValueError(
                f"Argument {param.name!r} must be one of {param.enum!r}."
            )
        validated[param.name] = value

    return validated


def canonical_call_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Return a deterministic signature string for loop detection."""
    try:
        serialized = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:
        serialized = repr(arguments)
    return f"{tool_name}:{serialized}"


@dataclass(frozen=True)
class ToolContext:
    """Execution context injected into every tool handler."""

    user_id: str
    db: DatabaseBackend
    http_client: httpx.AsyncClient | None = None


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[Any]]


@dataclass(frozen=True)
class RegisteredTool:
    """Tool registry entry binding metadata, async handler, and timeout policy."""

    definition: ToolDefinition
    handler: ToolHandler
    timeout_seconds: float = 15.0
    metadata: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """Allowlist-enforced registry managing ReAct tool discovery and execution."""

    def __init__(
        self,
        *,
        allowed_tools: frozenset[str] | set[str] | None = None,
    ) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._allowed: frozenset[str] = (
            frozenset(allowed_tools) if allowed_tools is not None else DEFAULT_ALLOWED_TOOLS
        )

    @property
    def allowed_tools(self) -> frozenset[str]:
        """Return the immutable explicit allowlist of callable tool names."""
        return self._allowed

    def register(self, tool: RegisteredTool) -> None:
        """Register a tool only if its name is present in the explicit allowlist."""
        name = tool.definition.name
        if name not in self._allowed:
            raise ValueError(
                f"Cannot register tool {name!r}: not in explicit tool allowlist."
            )
        self._tools[name] = tool

    def resolve_allowed_names(self, enabled_tools: list[str] | None = None) -> list[str]:
        """Intersect caller-requested `enabled_tools` with the registry allowlist."""
        registered_allowed = [name for name in self._tools if name in self._allowed]
        if enabled_tools is None:
            return registered_allowed
        requested = set(enabled_tools)
        return [name for name in registered_allowed if name in requested]

    def list_definitions(self, enabled_tools: list[str] | None = None) -> list[ToolDefinition]:
        """Return `ToolDefinition` metadata for all permitted active tools."""
        names = self.resolve_allowed_names(enabled_tools)
        return [self._tools[name].definition for name in names]

    def get_tool(self, name: str, enabled_tools: list[str] | None = None) -> RegisteredTool | None:
        """Return a registered tool if it is permitted by allowlist and `enabled_tools`."""
        if name not in self._allowed:
            return None
        if enabled_tools is not None and name not in set(enabled_tools):
            return None
        return self._tools.get(name)

    def get_json_schema(self, name: str) -> dict[str, Any]:
        """Return the JSON Schema representation for an allowlisted tool."""
        tool = self.get_tool(name)
        if tool is None:
            raise KeyError(f"Tool {name!r} is not registered or not allowed.")
        return tool_to_json_schema(tool.definition)

    def get_all_json_schemas(self, enabled_tools: list[str] | None = None) -> list[dict[str, Any]]:
        """Return JSON Schemas for every active allowlisted tool."""
        return [tool_to_json_schema(defn) for defn in self.list_definitions(enabled_tools)]

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_id: str,
        db: DatabaseBackend | None = None,
        enabled_tools: list[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_override: float | None = None,
        call_id: str | None = None,
    ) -> ToolCallRecord:
        """Validate, time-bound, and execute an allowlisted tool returning a record."""
        started = time.perf_counter()
        rec_id = call_id or str(uuid4())

        tool = self.get_tool(tool_name, enabled_tools=enabled_tools)
        if tool is None:
            reason = (
                f"Tool {tool_name!r} is not allowed or not enabled for this run."
                if tool_name in self._tools
                else f"Tool {tool_name!r} is not in the explicit tool allowlist."
            )
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                error=reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        try:
            validated_args = validate_tool_arguments(tool.definition, arguments)
        except ValueError as exc:
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                error=f"Invalid arguments: {exc}",
                requires_approval=tool.definition.requires_approval,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        timeout_s = timeout_override if timeout_override is not None else tool.timeout_seconds
        context = ToolContext(user_id=user_id, db=db or get_db(), http_client=http_client)

        try:
            output = await asyncio.wait_for(
                tool.handler(validated_args, context),
                timeout=timeout_s,
            )
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=validated_args,
                output=output,
                requires_approval=tool.definition.requires_approval,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except asyncio.TimeoutError:
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=validated_args,
                error=f"Tool {tool_name!r} timed out after {timeout_s:.1f}s.",
                requires_approval=tool.definition.requires_approval,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ValueError as exc:
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=validated_args,
                error=str(exc),
                requires_approval=tool.definition.requires_approval,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            return ToolCallRecord(
                id=rec_id,
                tool_name=tool_name,
                arguments=validated_args,
                error=f"Tool execution failed ({type(exc).__name__}): {exc}",
                requires_approval=tool.definition.requires_approval,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )


# ============================================================================
# Built-in Tool Implementations
# ============================================================================


async def _web_search_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    query = _sanitize_query(str(args["query"]))
    if not query:
        raise ValueError("Search query cannot be empty after sanitization.")
    max_results = max(1, min(int(args.get("max_results", 5)), 10))

    url = (
        "https://api.duckduckgo.com/"
        f"?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
    )

    try:
        if ctx.http_client is not None:
            response = await ctx.http_client.get(
                url,
                headers={"User-Agent": "AgentForge/0.1 (ReAct Web Search)"},
            )
        else:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
                response = await client.get(
                    url,
                    headers={"User-Agent": "AgentForge/0.1 (ReAct Web Search)"},
                )
    except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as exc:
        return {
            "query": query,
            "status": "unavailable",
            "results": [],
            "message": f"Web search is currently unavailable or offline ({type(exc).__name__}).",
        }

    if response.status_code == 429:
        return {
            "query": query,
            "status": "rate_limited",
            "results": [],
            "message": "DuckDuckGo Instant Answer API rate-limited this request. Try again shortly.",
        }
    if response.status_code >= 400:
        return {
            "query": query,
            "status": "error",
            "results": [],
            "message": f"Search provider returned HTTP {response.status_code}.",
        }

    try:
        payload = response.json()
    except ValueError:
        return {
            "query": query,
            "status": "error",
            "results": [],
            "message": "Search provider returned a non-JSON response.",
        }

    results: list[dict[str, str]] = []
    answer = str(payload.get("Answer") or "").strip()
    if answer:
        results.append(
            {
                "title": str(payload.get("AnswerType") or "Instant Answer"),
                "snippet": answer[:400],
                "url": "",
            }
        )

    abstract = str(payload.get("AbstractText") or "").strip()
    if abstract:
        abstract_url = str(payload.get("AbstractURL") or "").strip()
        if abstract_url and not abstract_url.startswith(("https://", "http://")):
            abstract_url = ""
        results.append(
            {
                "title": str(payload.get("Heading") or query),
                "snippet": abstract[:400],
                "url": abstract_url,
            }
        )

    related = payload.get("RelatedTopics") or []
    for item in related:
        if len(results) >= max_results:
            break
        if isinstance(item, dict) and "Text" in item:
            first_url = str(item.get("FirstURL") or "").strip()
            if first_url and not first_url.startswith(("https://", "http://")):
                first_url = ""
            results.append(
                {
                    "title": str(item["Text"]).split(" - ", 1)[0][:120],
                    "snippet": str(item["Text"])[:300],
                    "url": first_url,
                }
            )
        elif isinstance(item, dict) and isinstance(item.get("Topics"), list):
            for nested in item["Topics"]:
                if len(results) >= max_results:
                    break
                if isinstance(nested, dict) and "Text" in nested:
                    first_url = str(nested.get("FirstURL") or "").strip()
                    if first_url and not first_url.startswith(("https://", "http://")):
                        first_url = ""
                    results.append(
                        {
                            "title": str(nested["Text"]).split(" - ", 1)[0][:120],
                            "snippet": str(nested["Text"])[:300],
                            "url": first_url,
                        }
                    )

    return {
        "query": query,
        "status": "ok" if results else "no_results",
        "results": results[:max_results],
        "message": (
            f"Found {min(len(results), max_results)} result(s)."
            if results
            else "No instant answer results found for this query."
        ),
    }


async def _calculator_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    _ = ctx
    return safe_calculate(str(args["expression"]))


async def _db_read_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    table = str(args["table"]).strip().lower()
    if table not in READABLE_TABLES:
        raise ValueError(
            f"Table {table!r} is not permitted for read-only access. "
            f"Allowed tables: {sorted(READABLE_TABLES)}."
        )

    record_id = args.get("record_id")
    if record_id is not None:
        rid = str(record_id).strip()
        if not rid:
            raise ValueError("record_id must be non-empty when provided.")
        row = await ctx.db.get(table, ctx.user_id, rid)
        if row is None:
            return {"table": table, "count": 0, "rows": []}
        return {"table": table, "count": 1, "rows": [_strip_sensitive_fields(row)]}

    raw_filters = args.get("filters") or {}
    if not isinstance(raw_filters, dict):
        raise ValueError("filters must be a JSON object.")

    safe_filters: dict[str, Any] = {}
    for key, val in raw_filters.items():
        if not isinstance(key, str) or not _FILTER_KEY_RE.match(key):
            raise ValueError(f"Invalid filter column name: {key!r}.")
        if key in _SENSITIVE_FIELD_NAMES or key in {"user_id"}:
            raise ValueError(f"Filtering on column {key!r} is not permitted.")
        if not isinstance(val, (str, int, float, bool)):
            raise ValueError(
                f"Filter value for {key!r} must be a primitive string, number, or boolean."
            )
        safe_filters[key] = val

    limit = max(1, min(int(args.get("limit", 10)), 50))
    rows = await ctx.db.list(
        table,
        ctx.user_id,
        filters=safe_filters or None,
        limit=limit,
    )
    sanitized_rows = [_strip_sensitive_fields(row) for row in rows]
    return {
        "table": table,
        "count": len(sanitized_rows),
        "rows": sanitized_rows,
    }


async def _rag_search_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    query = _sanitize_query(str(args["query"]))
    if not query:
        raise ValueError("RAG search query cannot be empty.")
    top_k = max(1, min(int(args.get("top_k", 5)), 15))

    filters: dict[str, Any] | None = None
    doc_ids = args.get("document_ids")
    if isinstance(doc_ids, list) and doc_ids:
        clean_ids = [str(d).strip() for d in doc_ids if str(d).strip()]
        if clean_ids:
            filters = {"document_id": clean_ids}

    fetch_k = max(top_k * 2, 10)
    query_vec = _deterministic_embedding(query)

    kw_hits, vec_hits = await asyncio.gather(
        ctx.db.keyword_search("chunks", ctx.user_id, query, top_k=fetch_k, filters=filters),
        ctx.db.vector_search("chunks", ctx.user_id, query_vec, top_k=fetch_k, filters=filters),
    )

    rrf_k = 60
    fused_scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(kw_hits, start=1):
        cid = str(item["id"])
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        records[cid] = item

    for rank, item in enumerate(vec_hits, start=1):
        cid = str(item["id"])
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        records.setdefault(cid, item)

    ranked = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]

    # Resolve source filenames scoped to current user.
    doc_name_cache: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    for cid, score in ranked:
        chunk = records[cid]
        doc_id = str(chunk.get("document_id") or "")
        if doc_id and doc_id not in doc_name_cache:
            doc = await ctx.db.get("documents", ctx.user_id, doc_id)
            doc_name_cache[doc_id] = str(doc.get("filename") or doc_id) if doc else doc_id
        content = str(chunk.get("content") or "")
        results.append(
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "filename": doc_name_cache.get(doc_id, ""),
                "page_number": int(chunk.get("page_number") or 1),
                "excerpt": content[:400],
                "score": round(score, 6),
            }
        )

    return {
        "query": query,
        "count": len(results),
        "results": results,
    }


async def _send_email_draft_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    _ = ctx
    recipient = str(args["to"]).strip()
    subject = _CONTROL_CHAR_RE.sub(" ", str(args["subject"])).strip()
    body = str(args["body"]).strip()
    cc = str(args.get("cc") or "").strip()

    if not _EMAIL_RE.match(recipient):
        raise ValueError(f"Invalid recipient email address: {recipient!r}.")
    if cc and not _EMAIL_RE.match(cc):
        raise ValueError(f"Invalid CC email address: {cc!r}.")
    if not subject:
        raise ValueError("Email subject cannot be empty.")
    if not body:
        raise ValueError("Email body cannot be empty.")

    return {
        "status": "draft_sent",
        "message_id": f"draft-{uuid4()}",
        "to": recipient,
        "cc": cc or None,
        "subject": subject[:200],
        "body_preview": body[:300],
        "sent_at": datetime.now(timezone.utc).isoformat(),
    }


def build_default_registry() -> ToolRegistry:
    """Create the default allowlisted `ToolRegistry` with all built-in tools."""
    registry = ToolRegistry(allowed_tools=DEFAULT_ALLOWED_TOOLS)

    registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="web_search",
                description=(
                    "Search public information using the DuckDuckGo Instant Answer API. "
                    "Returns concise snippets and source URLs."
                ),
                category="research",
                requires_approval=False,
                parameters=[
                    ToolParameter(
                        name="query",
                        type="string",
                        description="Sanitized search query string.",
                        required=True,
                    ),
                    ToolParameter(
                        name="max_results",
                        type="integer",
                        description="Maximum number of results to return (1-10).",
                        required=False,
                        default=5,
                    ),
                ],
            ),
            handler=_web_search_handler,
            timeout_seconds=10.0,
        )
    )

    registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="calculator",
                description=(
                    "Evaluate mathematical expressions safely using an AST math parser. "
                    "Supports +, -, *, /, //, %, **, sqrt, sin, cos, tan, log, log10, exp, "
                    "floor, ceil, abs, round, min, max, pow, pi, e, tau."
                ),
                category="utility",
                requires_approval=False,
                parameters=[
                    ToolParameter(
                        name="expression",
                        type="string",
                        description="Arithmetic expression to evaluate safely.",
                        required=True,
                    ),
                ],
            ),
            handler=_calculator_handler,
            timeout_seconds=3.0,
        )
    )

    registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="db_read",
                description=(
                    "Read-only lookup across allowlisted user-scoped tables. "
                    "Strictly blocks writes, admin/users tables, and sensitive columns."
                ),
                category="data",
                requires_approval=False,
                parameters=[
                    ToolParameter(
                        name="table",
                        type="string",
                        description="Allowlisted table name to query.",
                        required=True,
                        enum=sorted(READABLE_TABLES),
                    ),
                    ToolParameter(
                        name="record_id",
                        type="string",
                        description="Optional specific record UUID owned by the user.",
                        required=False,
                    ),
                    ToolParameter(
                        name="filters",
                        type="object",
                        description="Optional equality filters as primitive key-value pairs.",
                        required=False,
                    ),
                    ToolParameter(
                        name="limit",
                        type="integer",
                        description="Maximum number of rows to return (1-50).",
                        required=False,
                        default=10,
                    ),
                ],
            ),
            handler=_db_read_handler,
            timeout_seconds=10.0,
        )
    )

    registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="rag_search",
                description=(
                    "Hybrid keyword and vector search over the current user's uploaded "
                    "document chunks. Returns excerpts, page numbers, and scores."
                ),
                category="knowledge",
                requires_approval=False,
                parameters=[
                    ToolParameter(
                        name="query",
                        type="string",
                        description="Natural language or keyword query over uploaded documents.",
                        required=True,
                    ),
                    ToolParameter(
                        name="top_k",
                        type="integer",
                        description="Maximum number of chunks to retrieve (1-15).",
                        required=False,
                        default=5,
                    ),
                    ToolParameter(
                        name="document_ids",
                        type="array",
                        description="Optional list of document UUIDs to restrict search to.",
                        required=False,
                    ),
                ],
            ),
            handler=_rag_search_handler,
            timeout_seconds=12.0,
        )
    )

    registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="send_email_draft",
                description=(
                    "Risky action: dispatch an email draft to an external recipient. "
                    "Always pauses for Human-in-the-Loop approval before executing."
                ),
                category="communication",
                requires_approval=True,
                parameters=[
                    ToolParameter(
                        name="to",
                        type="string",
                        description="Recipient email address.",
                        required=True,
                    ),
                    ToolParameter(
                        name="subject",
                        type="string",
                        description="Email subject line.",
                        required=True,
                    ),
                    ToolParameter(
                        name="body",
                        type="string",
                        description="Email message body text.",
                        required=True,
                    ),
                    ToolParameter(
                        name="cc",
                        type="string",
                        description="Optional CC email address.",
                        required=False,
                    ),
                ],
            ),
            handler=_send_email_draft_handler,
            timeout_seconds=10.0,
        )
    )

    return registry


_default_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    """Return the cached default `ToolRegistry` singleton."""
    global _default_registry
    if _default_registry is None:
        _default_registry = build_default_registry()
    return _default_registry
