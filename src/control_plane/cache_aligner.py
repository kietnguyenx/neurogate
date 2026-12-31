"""Station 2a — CacheAligner: Deterministic KV Prefix Cache Alignment (<1ms CPU).

Detects volatile/dynamic fields embedded in static prompt prefixes (ISO timestamps,
dates, UUIDs, session_id, request_id, trace_id, user_id, current_time) and relocates
them into a trailing `[Dynamic Metadata]` block at the end of the prompt.

Keeping the leading prefix 100% byte-identical across turns makes requests eligible
for 50-90% Provider KV Prefix Caching discounts (OpenAI, Gemini, Anthropic, llama.cpp).
"""

from __future__ import annotations

import copy
import hashlib
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

# Explicit dynamic key-value header line patterns (system or user headers)
_DYNAMIC_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\[|\()?"
    r"(?:session[_\-\s]?id|request[_\-\s]?id|trace[_\-\s]?id|correlation[_\-\s]?id|"
    r"span[_\-\s]?id|run[_\-\s]?id|user[_\-\s]?id|client[_\-\s]?id|tenant[_\-\s]?id|"
    r"current[_\-\s]?time|current[_\-\s]?date|current[_\-\s]?timestamp|server[_\-\s]?time|"
    r"timestamp|generated[_\-\s]?at|created[_\-\s]?at|utc[_\-\s]?now|now|x-request-id|"
    r"date|time)"
    r"\s*[:=]\s*[^\n]+?(?:\]|\))?\s*$",
    re.IGNORECASE,
)

# Inline dynamic key=value or key: value pairs inside lines
_INLINE_KV_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[,;|]))"
    r"(?:session[_\-]?id|request[_\-]?id|trace[_\-]?id|correlation[_\-]?id|"
    r"span[_\-]?id|run[_\-]?id|user[_\-]?id|client[_\-]?id|"
    r"current[_\-]?time|current[_\-]?date|timestamp|generated[_\-]?at|utc[_\-]?now)"
    r"\s*[:=]\s*['\"]?[^\s,;\])\"']+['\"]?",
    re.IGNORECASE,
)

# ISO-8601 full timestamps (e.g. 2026-12-31T14:32:59Z or 2026-12-31 14:32:59+07:00)
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)

# RFC-4122 UUIDs
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)

# Date line strictly in system/developer prompts (e.g. "Today is 2026-12-31" or "Date: 2026/12/31")
_SYSTEM_DATE_PHRASE_RE = re.compile(
    r"(?:today(?:'s date)?\s*(?:is|:)|current\s+date\s*(?:is|:)|ngày\s+hiện\s+tại\s*(?:là|:))\s*"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?",
    re.IGNORECASE,
)

_EMPTY_BRACKETS_RE = re.compile(r"\(\s*[,;|]*\s*\)|\[\s*[,;|]*\s*\]")
_MULTI_SEP_RE = re.compile(r"\s*[,;|]\s*(?=[,;|]|$)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_DYNAMIC_BLOCK_MARKER = "[Dynamic Metadata]"


@dataclass
class CacheAlignmentResult:
    """Result returned by CacheAligner.align()."""

    messages: list[dict[str, Any]]
    prefix_hash: str
    prefix_aligned: bool
    prefix_cache_hit: bool
    relocated_count: int
    extracted_metadata: list[str] = field(default_factory=list)
    static_prefix_chars: int = 0
    total_chars: int = 0
    static_prefix_ratio: float = 0.0
    estimated_kv_discount_pct: float = 0.0
    latency_ms: float = 0.0


class CacheAligner:
    """Relocates dynamic tokens from prompt prefixes to preserve KV cache reuse."""

    def __init__(self, max_tracked_prefixes: int = 2048) -> None:
        self.max_tracked_prefixes = max(32, max_tracked_prefixes)
        self._lock = threading.Lock()
        self._prefix_counts: OrderedDict[str, int] = OrderedDict()
        self._total_calls: int = 0
        self._prefix_hits: int = 0
        self._relocations_total: int = 0

    def _extract_from_text(self, text: str, is_system_role: bool) -> tuple[str, list[str]]:
        """Extract volatile metadata lines/tokens from a message string."""
        if not text or _DYNAMIC_BLOCK_MARKER in text:
            return text, []

        # Fast C-level pre-check for user messages to skip pure prose/JSON without dynamic headers
        if not is_system_role:
            low = text[:512].lower()
            if (
                "id" not in low
                and "time" not in low
                and "date" not in low
                and "[" not in low
            ):
                return text, []

        extracted: list[str] = []
        cleaned_lines: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line
            stripped = line.strip()
            if not stripped:
                cleaned_lines.append("")
                continue

            # Skip compact JSON lines directly (never contain prompt header metadata)
            if (stripped[0] == "{" and stripped[-1] == "}") or (stripped[0] == "[" and stripped[-1] == "]" and len(stripped) > 120):
                cleaned_lines.append(line)
                continue

            # 1. Full metadata header line (safe in both system and user prompts)
            if _DYNAMIC_LINE_RE.match(stripped):
                cleaned_val = stripped.strip("[]() -*•")
                if cleaned_val:
                    extracted.append(cleaned_val)
                continue

            # 2. Inline explicit key=value / key:value dynamic tags
            def _capture_inline(match: re.Match[str]) -> str:
                token = match.group(0).strip()
                if token:
                    extracted.append(token)
                return ""

            if "=" in line or ":" in line:
                line = _INLINE_KV_RE.sub(_capture_inline, line)

            # 3. System-only date phrases, standalone ISO timestamps & UUIDs
            if is_system_role:
                if "-" in line or "/" in line:
                    line = _SYSTEM_DATE_PHRASE_RE.sub(_capture_inline, line)
                    line = _ISO_TIMESTAMP_RE.sub(_capture_inline, line)
                    line = _UUID_RE.sub(_capture_inline, line)
            else:
                # In user messages, only strip standalone UUIDs/timestamps if inside
                # a bracketed header prefix like "[2026-12-31T10:00:00Z] ..."
                if stripped.startswith("[") and "]" in stripped[:80]:
                    bracket_end = stripped.index("]")
                    head = stripped[: bracket_end + 1]
                    if _ISO_TIMESTAMP_RE.search(head) or _UUID_RE.search(head):
                        extracted.append(head.strip("[] "))
                        line = stripped[bracket_end + 1 :].lstrip()

            # Clean up leftover punctuation/whitespace from inline removals
            if line != raw_line:
                line = _EMPTY_BRACKETS_RE.sub("", line)
                line = _MULTI_SEP_RE.sub("", line)
                line = _MULTI_SPACE_RE.sub(" ", line).strip(" ,;|")
                if not line.strip("[]()-*•:|;,. "):
                    continue

            cleaned_lines.append(line)

        if not extracted:
            return text, []

        cleaned = "\n".join(cleaned_lines)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
        return cleaned, extracted

    @staticmethod
    def _clone_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m, dict):
                cloned = dict(m)
                if isinstance(cloned.get("content"), list):
                    cloned["content"] = [dict(b) if isinstance(b, dict) else b for b in cloned["content"]]
                out.append(cloned)
            else:
                out.append(m.model_dump())
        return out

    @staticmethod
    def _append_trailing_metadata(msg: dict[str, Any], metadata_items: list[str]) -> None:
        deduped = list(dict.fromkeys(item.strip() for item in metadata_items if item.strip()))
        if not deduped:
            return
        block = f"\n\n{_DYNAMIC_BLOCK_MARKER}\n" + "\n".join(deduped)
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = (content.rstrip() + block).lstrip("\n")
        elif isinstance(content, list):
            content.append({"type": "text", "text": block.strip()})
        elif content is None:
            msg["content"] = block.strip()

    @staticmethod
    def _compute_static_prefix(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        include_tools_in_hash: bool = False,
    ) -> tuple[str, int, int]:
        """Compute canonical static prefix string and char counts."""
        system_parts: list[str] = []
        all_parts: list[str] = []

        for msg in messages:
            role = str(msg.get("role", ""))
            content = msg.get("content")
            text = ""
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            all_parts.append(text)
            if role in {"system", "developer"}:
                static_part = text.split(_DYNAMIC_BLOCK_MARKER, 1)[0].strip()
                if static_part:
                    system_parts.append(static_part)

        if system_parts:
            prefix_text = "\n---\n".join(system_parts)
        else:
            # Fall back to the static portion of the first message before dynamic metadata
            first_text = all_parts[0] if all_parts else ""
            prefix_text = first_text.split(_DYNAMIC_BLOCK_MARKER, 1)[0].strip()

        if include_tools_in_hash and tools:
            tool_names = sorted(
                str((t.get("function") or {}).get("name") or t.get("name") or "")
                for t in tools
                if isinstance(t, dict)
            )
            prefix_text = prefix_text + "\n__tools__:" + ",".join(tool_names)

        total_chars = sum(len(p) for p in all_parts)
        return prefix_text, len(prefix_text), total_chars

    def align(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        record_hit: bool = True,
    ) -> CacheAlignmentResult:
        """Align prompt messages so static prefixes stay byte-identical across turns."""
        t0 = time.perf_counter()
        aligned_msgs = self._clone_messages(messages)
        extracted_all: list[str] = []

        for msg in aligned_msgs:
            role = str(msg.get("role", ""))
            if role not in {"system", "developer", "user"}:
                continue
            is_system = role in {"system", "developer"}
            content = msg.get("content")
            if isinstance(content, str):
                cleaned, found = self._extract_from_text(content, is_system_role=is_system)
                if found:
                    msg["content"] = cleaned
                    extracted_all.extend(found)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                        cleaned, found = self._extract_from_text(block["text"], is_system_role=is_system)
                        if found:
                            block["text"] = cleaned
                            extracted_all.extend(found)

        if extracted_all and aligned_msgs:
            # Place trailing dynamic block at the end of the last user message (or last message)
            target_idx = len(aligned_msgs) - 1
            for idx in range(len(aligned_msgs) - 1, -1, -1):
                if str(aligned_msgs[idx].get("role", "")) == "user":
                    target_idx = idx
                    break
            self._append_trailing_metadata(aligned_msgs[target_idx], extracted_all)

        prefix_text, static_chars, total_chars = self._compute_static_prefix(aligned_msgs, tools=tools)
        prefix_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()

        prefix_cache_hit = False
        if record_hit:
            with self._lock:
                self._total_calls += 1
                self._relocations_total += len(extracted_all)
                if prefix_hash in self._prefix_counts:
                    prefix_cache_hit = True
                    self._prefix_hits += 1
                    self._prefix_counts[prefix_hash] += 1
                    self._prefix_counts.move_to_end(prefix_hash)
                else:
                    self._prefix_counts[prefix_hash] = 1
                    if len(self._prefix_counts) > self.max_tracked_prefixes:
                        self._prefix_counts.popitem(last=False)
        else:
            with self._lock:
                prefix_cache_hit = prefix_hash in self._prefix_counts

        static_ratio = round(min(1.0, static_chars / max(total_chars, 1)), 4)
        # Provider KV cache discounts are typically 50-90% on the cached static prefix portion
        estimated_kv_discount_pct = round(static_ratio * 75.0, 2) if prefix_cache_hit else 0.0
        prefix_aligned = bool(extracted_all) or prefix_cache_hit or (static_chars > 0)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return CacheAlignmentResult(
            messages=aligned_msgs,
            prefix_hash=prefix_hash,
            prefix_aligned=prefix_aligned,
            prefix_cache_hit=prefix_cache_hit,
            relocated_count=len(extracted_all),
            extracted_metadata=extracted_all,
            static_prefix_chars=static_chars,
            total_chars=total_chars,
            static_prefix_ratio=static_ratio,
            estimated_kv_discount_pct=estimated_kv_discount_pct,
            latency_ms=latency_ms,
        )

    def get_stats(self) -> dict[str, Any]:
        """Return live KV prefix alignment hit statistics."""
        with self._lock:
            hit_rate = self._prefix_hits / max(self._total_calls, 1)
            return {
                "total_calls": self._total_calls,
                "prefix_hits": self._prefix_hits,
                "prefix_hit_rate": round(hit_rate, 4),
                "relocations_total": self._relocations_total,
                "unique_prefixes": len(self._prefix_counts),
            }

    def reset(self) -> None:
        """Reset prefix tracking state (useful in tests and benchmarks)."""
        with self._lock:
            self._prefix_counts.clear()
            self._total_calls = 0
            self._prefix_hits = 0
            self._relocations_total = 0
