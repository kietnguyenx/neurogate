"""Station 2b — SemanticCache: Thread-Safe L1 Exact + L2 Vector Cosine Cache (<3ms CPU).

Combines:
  - L1 exact normalized text hash lookup (<0.2ms)
  - L2 pure-NumPy hashed word + char n-gram cosine similarity (<3ms, zero model downloads)
  - Strict safety guards: bypasses cache on tool calls, explicit no-cache headers,
    high-temperature non-deterministic sampling, numeric/citation mismatches, or differing PII.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_]+", re.UNICODE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TRIM_RE = re.compile(r"[^\w\sÀ-ỹ]", re.UNICODE)
_DYNAMIC_BLOCK_MARKER = "[Dynamic Metadata]"


@dataclass
class CacheLookupResult:
    """Result returned by SemanticCache.get()."""

    hit: bool
    level: Literal["miss", "L1", "L2"] = "miss"
    similarity: float = 0.0
    response: dict[str, Any] | None = None
    latency_ms: float = 0.0
    cache_key: str = ""
    bypass_reason: str | None = None


@dataclass
class _CacheEntry:
    cache_key: str
    namespace: str
    pii_fingerprint: str
    numeric_signature: tuple[str, ...]
    normalized_text: str
    vector: np.ndarray
    response: dict[str, Any]
    expires_at: float
    created_at: float


class SemanticCache:
    """Thread-safe LRU + TTL semantic response cache with L1 exact & L2 cosine tiers."""

    def __init__(
        self,
        threshold: float = 0.92,
        max_entries: int = 512,
        ttl_sec: int = 600,
        vector_dim: int = 1024,
    ) -> None:
        self.threshold = float(threshold)
        self.max_entries = max(16, int(max_entries))
        self.ttl_sec = max(1, int(ttl_sec))
        self.vector_dim = int(vector_dim)

        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._l1_hits: int = 0
        self._l2_hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._bypasses: int = 0

    @staticmethod
    def _extract_query_text(messages: list[dict[str, Any]]) -> str:
        """Build canonical text representation from messages (ignoring dynamic metadata block)."""
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = " ".join(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            else:
                text = ""
            # Strip trailing dynamic metadata block so identical queries with new timestamps hit cache
            if _DYNAMIC_BLOCK_MARKER in text:
                text = text.split(_DYNAMIC_BLOCK_MARKER, 1)[0]
            text = text.strip()
            if text:
                parts.append(f"{role}:{text}")
        return "\n".join(parts)

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower().strip()
        cleaned = _PUNCT_TRIM_RE.sub(" ", lowered)
        return _WHITESPACE_RE.sub(" ", cleaned).strip()

    @staticmethod
    def _pii_fingerprint(pii_map: dict[str, str] | None) -> str:
        if not pii_map:
            return ""
        canonical = json.dumps(sorted(pii_map.items()), ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _namespace_key(model: str, response_format: dict[str, Any] | None) -> str:
        fmt = ""
        if response_format:
            fmt = json.dumps(response_format, sort_keys=True, separators=(",", ":"))
        return f"{model.strip().lower()}|{fmt}"

    @staticmethod
    def _check_bypass(
        tools: list[dict[str, Any]] | None,
        bypass: bool,
        headers: dict[str, str] | None,
        temperature: float | None,
    ) -> str | None:
        if bypass:
            return "explicit_bypass"
        if tools:
            return "tools_present"
        if temperature is not None and temperature > 0.7:
            return "high_temperature"
        if headers:
            lowered = {k.lower(): str(v).lower() for k, v in headers.items()}
            if lowered.get("x-neurogate-cache-bypass") in {"1", "true", "yes"}:
                return "bypass_header"
            cache_ctrl = lowered.get("cache-control", "")
            if "no-cache" in cache_ctrl or "no-store" in cache_ctrl:
                return "cache_control_no_cache"
        return None

    def _embed(self, normalized_text: str) -> np.ndarray:
        """Pure-NumPy signed feature hashing over word unigrams/bigrams and char 3/4-grams."""
        vec = np.zeros(self.vector_dim, dtype=np.float32)
        if not normalized_text:
            return vec

        words = _WORD_RE.findall(normalized_text)
        dim = self.vector_dim

        # Word unigrams (weight 2.0) and bigrams (weight 1.5)
        for idx, word in enumerate(words):
            h = zlib.crc32(f"w:{word}".encode("utf-8"))
            bucket = h % dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[bucket] += sign * 2.0

            if idx + 1 < len(words):
                bi = f"b:{word}_{words[idx + 1]}"
                hb = zlib.crc32(bi.encode("utf-8"))
                vec[hb % dim] += (1.0 if ((hb >> 16) & 1) == 0 else -1.0) * 1.5

        # Character 3-grams and 4-grams (captures Vietnamese diacritics & inflection similarity)
        compact = f" {normalized_text[:512]} "
        n_chars = len(compact)
        for n, weight, step in ((3, 0.8, 2), (4, 1.0, 2)):
            if n_chars < n:
                continue
            for i in range(0, n_chars - n + 1, step):
                gram = compact[i : i + n]
                hg = zlib.crc32(gram.encode("utf-8"))
                vec[hg % dim] += (1.0 if ((hg >> 16) & 1) == 0 else -1.0) * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, entry in self._entries.items() if entry.expires_at <= now]
        for k in expired_keys:
            del self._entries[k]
            self._evictions += 1

    def get(
        self,
        messages: list[dict[str, Any]],
        model: str = "",
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        pii_map: dict[str, str] | None = None,
        bypass: bool = False,
        headers: dict[str, str] | None = None,
        temperature: float | None = None,
    ) -> CacheLookupResult:
        """Look up a cached response using L1 exact hash then L2 cosine similarity."""
        t0 = time.perf_counter()
        bypass_reason = self._check_bypass(tools=tools, bypass=bypass, headers=headers, temperature=temperature)
        if bypass_reason is not None:
            with self._lock:
                self._bypasses += 1
            return CacheLookupResult(
                hit=False,
                level="miss",
                similarity=0.0,
                response=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                bypass_reason=bypass_reason,
            )

        raw_text = self._extract_query_text(messages)
        norm_text = self._normalize_text(raw_text)
        if not norm_text:
            return CacheLookupResult(
                hit=False,
                level="miss",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )

        namespace = self._namespace_key(model, response_format)
        pii_fp = self._pii_fingerprint(pii_map)
        l1_key = hashlib.sha256(f"{namespace}|{pii_fp}|{norm_text}".encode("utf-8")).hexdigest()
        now = time.monotonic()

        with self._lock:
            self._purge_expired_locked(now)

            # L1: exact normalized text + namespace + PII fingerprint match
            entry = self._entries.get(l1_key)
            if entry is not None:
                self._entries.move_to_end(l1_key)
                self._l1_hits += 1
                return CacheLookupResult(
                    hit=True,
                    level="L1",
                    similarity=1.0,
                    response=copy.deepcopy(entry.response),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    cache_key=l1_key,
                )

            # L2: cosine similarity across eligible entries in the same namespace & PII scope
            candidates = [
                e
                for e in self._entries.values()
                if e.namespace == namespace and e.pii_fingerprint == pii_fp
            ]

        if candidates:
            query_nums = tuple(_NUMBER_RE.findall(norm_text))
            eligible = [c for c in candidates if c.numeric_signature == query_nums]
            if eligible:
                query_vec = self._embed(norm_text)
                mat = np.stack([c.vector for c in eligible], axis=0)
                sims = mat @ query_vec
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim >= self.threshold:
                    matched = eligible[best_idx]
                    with self._lock:
                        if matched.cache_key in self._entries:
                            self._entries.move_to_end(matched.cache_key)
                        self._l2_hits += 1
                    return CacheLookupResult(
                        hit=True,
                        level="L2",
                        similarity=round(best_sim, 4),
                        response=copy.deepcopy(matched.response),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        cache_key=matched.cache_key,
                    )

        with self._lock:
            self._misses += 1
        return CacheLookupResult(
            hit=False,
            level="miss",
            similarity=0.0,
            response=None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            cache_key=l1_key,
        )

    def set(
        self,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        model: str = "",
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        pii_map: dict[str, str] | None = None,
        bypass: bool = False,
        headers: dict[str, str] | None = None,
        temperature: float | None = None,
        ttl_sec: int | None = None,
    ) -> bool:
        """Store a response in L1 + L2 cache unless bypassed."""
        if self._check_bypass(tools=tools, bypass=bypass, headers=headers, temperature=temperature) is not None:
            return False

        raw_text = self._extract_query_text(messages)
        norm_text = self._normalize_text(raw_text)
        if not norm_text:
            return False

        namespace = self._namespace_key(model, response_format)
        pii_fp = self._pii_fingerprint(pii_map)
        l1_key = hashlib.sha256(f"{namespace}|{pii_fp}|{norm_text}".encode("utf-8")).hexdigest()
        now = time.monotonic()
        effective_ttl = max(1, int(ttl_sec if ttl_sec is not None else self.ttl_sec))

        entry = _CacheEntry(
            cache_key=l1_key,
            namespace=namespace,
            pii_fingerprint=pii_fp,
            numeric_signature=tuple(_NUMBER_RE.findall(norm_text)),
            normalized_text=norm_text,
            vector=self._embed(norm_text),
            response=copy.deepcopy(response),
            expires_at=now + effective_ttl,
            created_at=now,
        )

        with self._lock:
            self._purge_expired_locked(now)
            self._entries[l1_key] = entry
            self._entries.move_to_end(l1_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
        return True

    def clear(self) -> None:
        """Clear all entries and reset cache metrics."""
        with self._lock:
            self._entries.clear()
            self._l1_hits = 0
            self._l2_hits = 0
            self._misses = 0
            self._evictions = 0
            self._bypasses = 0

    def get_stats(self) -> dict[str, Any]:
        """Return thread-safe cache hit/miss/eviction statistics."""
        with self._lock:
            total_hits = self._l1_hits + self._l2_hits
            lookups = total_hits + self._misses
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "threshold": self.threshold,
                "ttl_sec": self.ttl_sec,
                "l1_hits": self._l1_hits,
                "l2_hits": self._l2_hits,
                "total_hits": total_hits,
                "misses": self._misses,
                "bypasses": self._bypasses,
                "evictions": self._evictions,
                "hit_rate": round(total_hits / max(lookups, 1), 4),
            }
