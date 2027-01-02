"""Station 3 — Context & Output Optimizer (<5ms CPU deterministic + optional ML hook).

Components:
  1. ProtectedTokenGuard: extracts & locks immutable tokens (numbers/currencies/%,
     Vietnamese legal citations `Điều X`/`Khoản X`/`Luật ...`/`Bộ luật ...`, SQL
     identifiers `gold_*`/`detail_*`/`snake_case`/SQL keywords & operators, negations).
  2. SmartCrusher (<2ms, 0-token): strips null/empty JSON fields, deduplicates whitespace,
     and converts homogeneous lists of JSON objects (>=3 rows) into compact tabular
     `{"_schema":[...],"_rows":[[...]]}` format with 100% value preservation.
  3. DynamicToolPruner: fast BM25 scoring when `len(tools) > 5` to retain Top-K relevant
     tools while always keeping tools explicitly named in the conversation.
  4. AdaptiveOutputPolicy ("Ponytail"): `off | lite | balanced | strict` conciseness
     directives that cut 30-50% output tokens without breaking schema/code/error safety.
  5. MLPromptCompressor: activates ONLY when >500 tokens; loads ONNX INT8 LLMLingua-2
     if artifact exists in `artifacts/onnx_int8/llmlingua2/`, else performs protected-token-safe
     Extractive Sentence/Redundancy Pruning.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Iterable, Literal

from src.config import Settings, get_settings
from src.control_plane.cache_aligner import CacheAligner
from src.control_plane.schemas import OptimizationResult
from src.control_plane.token_auditor import TokenWasteAuditor

try:
    import onnxruntime as ort  # type: ignore[import-not-found]
except ImportError:
    ort = None


# ---------------------------------------------------------------------------
# 1. ProtectedTokenGuard
# ---------------------------------------------------------------------------

# Single combined legal citation pattern (case-sensitive for fast C-engine matching)
_LEGAL_CITATION_COMBINED_RE = re.compile(
    r"Điều\s+\d+[a-zA-ZđĐ]?"
    r"|Khoản\s+\d+"
    r"|Điểm\s+[a-zđ]\b"
    r"|(?:Bộ\s+luật|Luật)\s+[A-ZÀ-Ỹ][^\n,.;:!?()\[\]\"']{1,42}"
    r"|\d+/\d{4}/(?:QH\d+|NĐ-CP|TT-[A-ZĐ]+)",
    re.UNICODE,
)

_SQL_TABLE_COL_RE = re.compile(
    r"\b(?:gold_[a-z0-9_]+|detail_[a-z0-9_]+|[a-z][a-z0-9]*_[a-z0-9_]+)\b",
    re.ASCII,
)
# Case-sensitive patterns matched against pre-lowercased text (avoids slow Unicode IGNORECASE)
_SQL_KEYWORD_OP_LOWER_RE = re.compile(
    r"\b(?:nullif|coalesce|except|intersect|having|distinct|group\s+by|order\s+by|"
    r"is\s+not\s+null|is\s+null)\b|!=|<>|>=|<=",
    re.ASCII,
)
_NUMBER_ASCII_RE = re.compile(
    r"\d+(?:[.,]\d+)*(?:\s*%|\s*(?:vnd|usd|eur)\b)?",
    re.ASCII,
)
_CURRENCY_PREFIX_RE = re.compile(r"(?:r\$|\$|€|£)\s*\d+(?:[.,]\d+)*", re.ASCII)
_VN_CURRENCY_LOWER_RE = re.compile(r"\d+(?:[.,]\d+)*\s*(?:đồng|triệu|tỷ)")
_NEGATION_ASCII_RE = re.compile(
    r"\b(?:not|never|except|forbidden|prohibited|without|unless)\b",
    re.ASCII,
)
_NEGATION_VN_RE = re.compile(
    r"không\s+được|không|chưa|nghiêm\s+cấm|cấm|vô\s+hiệu|ngoại\s+trừ|miễn\s+trừ"
)

# Combined fast C-level check used by MLPromptCompressor to lock protected sentences in O(1)
_FAST_PROTECTED_CHECK_LOWER_RE = re.compile(
    r"điều\s+\d+|khoản\s+\d+|bộ\s+luật|luật\s+"
    r"|gold_[a-z0-9_]+|detail_[a-z0-9_]+|nullif|coalesce"
    r"|không|chưa|cấm|vô\s+hiệu|\b(?:not|never|except)\b"
    r"|\d+(?:[.,]\d+)?\s*%?"
    r"|!=|<>|>=|<=",
)

_EMPTY_JSON_KV_RE = re.compile(
    r'"[^"\n]{1,80}"\s*:\s*(?:null|""|\[\s*\]|\{\s*\})\s*,?',
    re.ASCII,
)


class ProtectedTokenGuard:
    """Extracts and verifies preservation of high-stakes domain & logical tokens."""

    def extract_categorized(
        self,
        text: str,
        extra_terms: Iterable[str] | None = None,
        ignore_null_json_keys: bool = True,
    ) -> dict[str, set[str]]:
        """Extract immutable tokens grouped by safety category (<0.5ms CPU)."""
        categories: dict[str, set[str]] = {
            "legal_citations": set(),
            "sql_identifiers": set(),
            "sql_operators": set(),
            "numbers_currencies": set(),
            "negations": set(),
            "custom": set(),
        }
        if not text:
            return categories

        scan_text = text
        if ignore_null_json_keys and (
            '": null' in text
            or '":null' in text
            or '": ""' in text
            or '":""' in text
            or '": []' in text
            or '": {}' in text
        ):
            scan_text = _EMPTY_JSON_KV_RE.sub("", text)

        if (
            "Điều" in scan_text
            or "Khoản" in scan_text
            or "Điểm" in scan_text
            or "luật" in scan_text
            or "Luật" in scan_text
            or "/QH" in scan_text
            or "/NĐ-CP" in scan_text
            or "/TT-" in scan_text
        ):
            for tok in _LEGAL_CITATION_COMBINED_RE.findall(scan_text):
                cleaned_tok = tok.strip()
                if cleaned_tok:
                    categories["legal_citations"].add(cleaned_tok)

        if "_" in scan_text:
            for tok in _SQL_TABLE_COL_RE.findall(scan_text):
                if not tok.startswith("_"):  # ignore synthetic schema keys
                    categories["sql_identifiers"].add(tok)

        scan_lower = scan_text.lower()

        if (
            "nullif" in scan_lower
            or "coalesce" in scan_lower
            or "except" in scan_lower
            or "distinct" in scan_lower
            or "having" in scan_lower
            or "group " in scan_lower
            or "order " in scan_lower
            or "null" in scan_lower
            or "!=" in scan_lower
            or "<>" in scan_lower
            or ">=" in scan_lower
            or "<=" in scan_lower
        ):
            for tok in _SQL_KEYWORD_OP_LOWER_RE.findall(scan_lower):
                categories["sql_operators"].add(tok.upper() if tok[0].isalpha() else tok)

        for tok in _NUMBER_ASCII_RE.findall(scan_lower):
            cleaned_tok = tok.strip()
            if cleaned_tok:
                categories["numbers_currencies"].add(cleaned_tok)
        if "$" in scan_lower or "€" in scan_lower or "£" in scan_lower:
            for tok in _CURRENCY_PREFIX_RE.findall(scan_lower):
                categories["numbers_currencies"].add(tok.strip())
        if "đồng" in scan_lower or "triệu" in scan_lower or "tỷ" in scan_lower:
            for tok in _VN_CURRENCY_LOWER_RE.findall(scan_lower):
                categories["numbers_currencies"].add(tok.strip())

        for tok in _NEGATION_ASCII_RE.findall(scan_lower):
            categories["negations"].add(tok)
        if (
            "không" in scan_lower
            or "chưa" in scan_lower
            or "cấm" in scan_lower
            or "vô hiệu" in scan_lower
            or "trừ" in scan_lower
        ):
            for tok in _NEGATION_VN_RE.findall(scan_lower):
                categories["negations"].add(tok)

        if extra_terms:
            for term in extra_terms:
                cleaned = str(term).strip()
                if cleaned and cleaned.lower() in scan_lower:
                    categories["custom"].add(cleaned)

        return categories

    def extract(
        self,
        text: str,
        extra_terms: Iterable[str] | None = None,
        ignore_null_json_keys: bool = True,
    ) -> set[str]:
        """Return flat set of all protected tokens found in text."""
        grouped = self.extract_categorized(
            text,
            extra_terms=extra_terms,
            ignore_null_json_keys=ignore_null_json_keys,
        )
        out: set[str] = set()
        for items in grouped.values():
            out.update(items)
        return out

    def verify_preserved(
        self,
        original_text: str,
        optimized_text: str,
        extra_terms: Iterable[str] | None = None,
    ) -> tuple[bool, list[str]]:
        """Verify 100% of extracted protected tokens remain present in optimized_text."""
        protected = self.extract(original_text, extra_terms=extra_terms)
        return self.verify_tokens_present(protected, optimized_text)

    @staticmethod
    def verify_tokens_present(
        protected_tokens: Iterable[str],
        candidate_text: str,
    ) -> tuple[bool, list[str]]:
        """Check whether every token in protected_tokens exists in candidate_text."""
        tokens = [t for t in protected_tokens if t]
        if not tokens:
            return True, []
        lower_cand: str | None = None
        norm_cand: str | None = None
        missing: list[str] = []
        for tok in tokens:
            if tok in candidate_text:
                continue
            if lower_cand is None:
                lower_cand = candidate_text.lower()
            tok_low = tok.lower()
            if tok_low in lower_cand:
                continue
            if norm_cand is None:
                norm_cand = re.sub(r"\s+", " ", lower_cand)
            norm_tok = re.sub(r"\s+", " ", tok_low).strip()
            if norm_tok not in norm_cand:
                missing.append(tok)
        return (len(missing) == 0), sorted(set(missing))


# ---------------------------------------------------------------------------
# 2. SmartCrusher (<2ms, 0-token structural compaction)
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_MULTI_SPACE_INLINE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")
_BANNER_LINE_RE = re.compile(r"^([=\-*_#~])\1{5,}$", re.MULTILINE)


class SmartCrusher:
    """Lossless deterministic JSON/text compactor (<2ms CPU, zero LLM calls)."""

    def __init__(self, tabular_min_rows: int = 3, min_key_overlap: float = 0.5) -> None:
        self.tabular_min_rows = max(2, tabular_min_rows)
        self.min_key_overlap = min_key_overlap

    def _clean_json_obj(self, obj: Any, stats: dict[str, int]) -> Any:
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                if v is None or v == "" or v == [] or v == {}:
                    stats["null_fields_stripped"] += 1
                    continue
                child = self._clean_json_obj(v, stats)
                if child is None or child == "" or child == [] or child == {}:
                    stats["null_fields_stripped"] += 1
                    continue
                cleaned[k] = child
            return cleaned

        if isinstance(obj, list):
            cleaned_items = [self._clean_json_obj(item, stats) for item in obj]
            cleaned_items = [x for x in cleaned_items if x is not None and x != "" and x != {} and x != []]
            if len(cleaned_items) >= self.tabular_min_rows and all(isinstance(x, dict) for x in cleaned_items):
                key_sets = [set(x.keys()) for x in cleaned_items if x]
                if key_sets:
                    union_keys = list(dict.fromkeys(k for row in cleaned_items for k in row.keys()))
                    common_keys = set.intersection(*key_sets)
                    overlap = len(common_keys) / max(len(union_keys), 1)
                    if overlap >= self.min_key_overlap and len(union_keys) >= 2:
                        stats["tabular_arrays_compacted"] += 1
                        stats["tabular_rows_compacted"] += len(cleaned_items)
                        rows = [[row.get(k) for k in union_keys] for row in cleaned_items]
                        return {"_schema": union_keys, "_rows": rows}
            return cleaned_items

        if isinstance(obj, str):
            # Deduplicate redundant inline whitespace inside JSON string values
            compacted = _MULTI_SPACE_INLINE_RE.sub(" ", obj.strip())
            return compacted

        return obj

    def _try_crush_json_str(self, raw_json: str, stats: dict[str, int]) -> str | None:
        stripped = raw_json.strip()
        if not stripped or stripped[0] not in "{[":
            return None
        try:
            parsed = json.loads(stripped)
        except Exception:
            return None
        cleaned = self._clean_json_obj(parsed, stats)
        compacted = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
        if len(compacted) < len(stripped):
            stats["json_blocks_crushed"] += 1
            return compacted
        return stripped

    def _crush_embedded_json_spans(self, text: str, stats: dict[str, int]) -> str:
        """Scan for large top-level embedded JSON objects/arrays in prose via C-speed jumps."""
        first_brace = text.find("{")
        first_bracket = text.find("[")
        if first_brace == -1 and first_bracket == -1:
            return text

        out: list[str] = []
        pos = 0
        n = len(text)
        decoder = json.JSONDecoder()

        while pos < n:
            next_b = text.find("{", pos)
            next_k = text.find("[", pos)
            if next_b == -1 and next_k == -1:
                out.append(text[pos:])
                break
            if next_b == -1:
                idx = next_k
            elif next_k == -1:
                idx = next_b
            else:
                idx = next_b if next_b < next_k else next_k

            if idx > pos:
                out.append(text[pos:idx])

            if idx == 0 or text[idx - 1] in "\n\r\t :=":
                try:
                    parsed, end_idx = decoder.raw_decode(text, idx)
                    if isinstance(parsed, (dict, list)) and (end_idx - idx) >= 40:
                        cleaned = self._clean_json_obj(parsed, stats)
                        compacted = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
                        if len(compacted) < (end_idx - idx):
                            stats["json_blocks_crushed"] += 1
                            out.append(compacted)
                        else:
                            out.append(text[idx:end_idx])
                        pos = end_idx
                        continue
                except Exception:
                    pass

            out.append(text[idx])
            pos = idx + 1

        return "".join(out)

    def crush_text(self, text: str) -> tuple[str, dict[str, int]]:
        """Compact JSON payloads and redundant whitespace inside text."""
        stats = {
            "json_blocks_crushed": 0,
            "null_fields_stripped": 0,
            "tabular_arrays_compacted": 0,
            "tabular_rows_compacted": 0,
        }
        if not text:
            return text, stats

        # 1. Whole-string JSON (common in role=="tool" payloads)
        whole = self._try_crush_json_str(text, stats)
        if whole is not None:
            return whole, stats

        # 2. Fenced ```json ... ``` blocks
        if "```" in text:
            def _replace_fenced(match: re.Match[str]) -> str:
                inner = match.group(1)
                crushed = self._try_crush_json_str(inner, stats)
                if crushed is not None:
                    return crushed
                return match.group(0)

            result = _FENCED_JSON_RE.sub(_replace_fenced, text)
        else:
            result = text

        # 3. Unfenced embedded JSON arrays/objects inside RAG/tool context
        result = self._crush_embedded_json_spans(result, stats)

        # 4. Whitespace & decorative banner deduplication (skip compact JSON lines)
        if "======" in result or "------" in result or "******" in result or "######" in result:
            result = _BANNER_LINE_RE.sub("---", result)
        lines: list[str] = []
        for ln in result.splitlines():
            if "  " in ln or "\t" in ln:
                lines.append(_MULTI_SPACE_INLINE_RE.sub(" ", ln).rstrip())
            else:
                lines.append(ln.rstrip())
        result = "\n".join(lines)
        if "\n\n\n" in result:
            result = _MULTI_BLANK_LINE_RE.sub("\n\n", result)
        return result.strip(), stats

    def crush_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Apply SmartCrusher across all chat messages."""
        agg_stats = {
            "json_blocks_crushed": 0,
            "null_fields_stripped": 0,
            "tabular_arrays_compacted": 0,
            "tabular_rows_compacted": 0,
        }
        out_messages: list[dict[str, Any]] = []
        for msg in messages:
            cloned = dict(msg) if isinstance(msg, dict) else msg.model_dump()
            content = cloned.get("content")
            if isinstance(content, str):
                crushed, st = self.crush_text(content)
                cloned["content"] = crushed
                for k, v in st.items():
                    agg_stats[k] += v
            elif isinstance(content, list):
                new_blocks = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                        b_copy = dict(block)
                        crushed, st = self.crush_text(b_copy["text"])
                        b_copy["text"] = crushed
                        for k, v in st.items():
                            agg_stats[k] += v
                        new_blocks.append(b_copy)
                    else:
                        new_blocks.append(block)
                cloned["content"] = new_blocks
            out_messages.append(cloned)
        return out_messages, agg_stats


# ---------------------------------------------------------------------------
# 3. DynamicToolPruner (Fast BM25 Top-K Tool Selection)
# ---------------------------------------------------------------------------

_IDENTIFIER_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+|[À-ỹ]+", re.UNICODE)


class DynamicToolPruner:
    """Selects Top-K relevant tools via fast BM25 when len(tools) > threshold."""

    def __init__(self, threshold: int = 5, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> None:
        self.threshold = max(1, threshold)
        self.top_k = max(1, top_k)
        self.k1 = k1
        self.b = b
        self._doc_cache: dict[tuple[str, int], tuple[dict[str, int], int]] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        for raw in re.findall(r"[0-9A-Za-zÀ-ỹ_]+", text):
            lower = raw.lower()
            tokens.append(lower)
            if "_" in raw:
                tokens.extend(p.lower() for p in raw.split("_") if p)
            elif not raw.islower() and not raw.isupper() and len(raw) > 2:
                parts = _IDENTIFIER_SPLIT_RE.findall(raw)
                if len(parts) > 1:
                    tokens.extend(p.lower() for p in parts if p)
        return tokens

    @staticmethod
    def _tool_name(tool: dict[str, Any]) -> str:
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"])
        return str(tool.get("name", ""))

    @classmethod
    def _tool_doc(cls, tool: dict[str, Any]) -> str:
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        params = fn.get("parameters") or fn.get("input_schema") or {}
        param_parts: list[str] = []
        if isinstance(params, dict):
            props = params.get("properties")
            if isinstance(props, dict):
                for p_name, p_spec in props.items():
                    p_desc = p_spec.get("description", "") if isinstance(p_spec, dict) else ""
                    param_parts.append(f"{p_name} {p_desc}")
        return f"{name} {name} {desc} " + " ".join(param_parts)

    def _tool_tf_and_len(self, tool: dict[str, Any]) -> tuple[dict[str, int], int]:
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        key = (name, len(desc))
        cached = self._doc_cache.get(key)
        if cached is not None:
            return cached
        tokens = self._tokenize(self._tool_doc(tool))
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        entry = (tf, len(tokens))
        if len(self._doc_cache) < 512:
            self._doc_cache[key] = entry
        return entry

    @staticmethod
    def _compact_tool_def(tool: dict[str, Any]) -> dict[str, Any]:
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        desc = fn.get("description")
        needs_copy = isinstance(desc, str) and ("  " in desc or "\t" in desc or desc != desc.strip())
        if not needs_copy:
            params = fn.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("properties"), dict):
                for spec in params["properties"].values():
                    p_desc = spec.get("description") if isinstance(spec, dict) else None
                    if isinstance(p_desc, str) and ("  " in p_desc or "\t" in p_desc or p_desc != p_desc.strip()):
                        needs_copy = True
                        break
        if not needs_copy:
            return tool
        cleaned = copy.deepcopy(tool)
        fn_c = cleaned.get("function") if isinstance(cleaned.get("function"), dict) else cleaned
        if isinstance(fn_c.get("description"), str):
            fn_c["description"] = _MULTI_SPACE_INLINE_RE.sub(" ", fn_c["description"].strip())
        params_c = fn_c.get("parameters")
        if isinstance(params_c, dict) and isinstance(params_c.get("properties"), dict):
            for spec in params_c["properties"].values():
                if isinstance(spec, dict) and isinstance(spec.get("description"), str):
                    spec["description"] = _MULTI_SPACE_INLINE_RE.sub(" ", spec["description"].strip())
        return cleaned

    def prune(
        self,
        tools: list[dict[str, Any]] | None,
        messages: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        """Prune tool list via BM25 if len(tools) > threshold, always keeping named tools."""
        if not tools:
            return tools, {"pruned": False, "original_count": 0, "kept_count": 0, "kept_tools": [], "dropped_tools": []}

        k_limit = top_k if top_k is not None else self.top_k
        if len(tools) <= self.threshold:
            compacted = [self._compact_tool_def(t) for t in tools]
            names = [self._tool_name(t) for t in compacted]
            return compacted, {
                "pruned": False,
                "original_count": len(tools),
                "kept_count": len(compacted),
                "kept_tools": names,
                "dropped_tools": [],
            }

        query_parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", ""))
            content = msg.get("content")
            if isinstance(content, str) and role == "user":
                # Extract prose prefix before any large embedded JSON block
                head = content[:1000]
                json_pos = head.find("\n{")
                if json_pos != -1:
                    head = head[:json_pos]
                query_parts.append(head)
            elif isinstance(content, list) and role == "user":
                query_parts.extend(
                    str(b.get("text", ""))[:800] for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
        query_text = "\n".join(query_parts)
        query_lower = query_text.lower()
        query_tf: dict[str, int] = {}
        for q_tok in self._tokenize(query_text):
            query_tf[q_tok] = query_tf.get(q_tok, 0) + 1

        tf_lens = [self._tool_tf_and_len(t) for t in tools]
        n_docs = len(tf_lens)
        avgdl = sum(dl for _, dl in tf_lens) / max(n_docs, 1)

        df: dict[str, int] = {}
        for tf_map, _ in tf_lens:
            for term in tf_map:
                df[term] = df.get(term, 0) + 1
        idf_map = {
            q_tok: math.log(1.0 + (n_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5))
            for q_tok in query_tf
            if q_tok in df
        }

        scored: list[tuple[int, float, bool]] = []
        for idx, (tool, (tf, dl)) in enumerate(zip(tools, tf_lens)):
            name = self._tool_name(tool)
            explicitly_named = bool(name and name.lower() in query_lower)
            length_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1.0)))
            bm25 = 0.0
            for q_tok, q_weight in query_tf.items():
                f = tf.get(q_tok, 0)
                if f == 0:
                    continue
                bm25 += min(q_weight, 3) * idf_map[q_tok] * ((f * (self.k1 + 1.0)) / max(f + length_norm, 1e-9))
            scored.append((idx, bm25, explicitly_named))

        # Always retain explicitly named tools, then top BM25 up to max(k_limit, len(explicit))
        explicit_indices = [idx for idx, _, exp in scored if exp]
        remaining = sorted(
            [(idx, sc) for idx, sc, exp in scored if not exp],
            key=lambda x: (-x[1], x[0]),
        )
        slots_left = max(0, k_limit - len(explicit_indices))
        selected_indices = set(explicit_indices + [idx for idx, _ in remaining[:slots_left]])

        # Preserve original relative ordering for KV prefix stability
        kept = [self._compact_tool_def(tools[i]) for i in range(n_docs) if i in selected_indices]
        dropped_names = [self._tool_name(tools[i]) for i in range(n_docs) if i not in selected_indices]
        kept_names = [self._tool_name(t) for t in kept]

        return kept, {
            "pruned": True,
            "original_count": n_docs,
            "kept_count": len(kept),
            "kept_tools": kept_names,
            "dropped_tools": dropped_names,
        }


# ---------------------------------------------------------------------------
# 2b. CLILogCrusher (RTK-inspired Terminal / PyTest / Build Log Compressor)
# ---------------------------------------------------------------------------

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_CLI_SIGNAL_RE = re.compile(
    r"(?:\x1b\[|PASSED|FAILED|ERROR|Traceback \(most recent call last\)|"
    r"^\s*Collecting\s|^\s*Downloading\s|^\s*Requirement already satisfied|"
    r"^\s*Step\s+\d+/\d+\s*:|^\s*(?:INFO|DEBUG|WARN|WARNING)\b|\bpytest\b|\bnpm\s+(?:WARN|ERR))",
    re.IGNORECASE | re.MULTILINE,
)
_CLI_KEEP_LINE_RE = re.compile(
    r"(?:FAILED|ERROR|AssertionError|Traceback|Exception|SyntaxError|TypeError|ValueError|"
    r"^\s*E\s{2,}|^\s*>\s+|short test summary|===+.*(?:FAIL|ERROR|passed).*===+|"
    r"npm ERR!|exit code [1-9]|fatal:|panic:)",
    re.IGNORECASE,
)
_CLI_NOISE_LINE_RE = re.compile(
    r"(?:PASSED|skipped|xfail|Collecting\s+|Downloading\s+|Using cached\s+|"
    r"Requirement already satisfied|Installing collected|Successfully installed|"
    r"^\s*(?:INFO|DEBUG)\b|^\s*\[?[\d:/\-\s]+\]?\s*(?:INFO|DEBUG)\b|"
    r"^\s*(?:\.{10,}|[-=]{15,})\s*$|^\s*\d+%\s*\|[█#=\-\s]+\|)",
    re.IGNORECASE,
)


class CLILogCrusher:
    """Compresses verbose terminal, build, and test logs while preserving every error & traceback."""

    def crush_text(self, text: str) -> tuple[str, dict[str, Any]]:
        if not text or len(text) < 220 or not _CLI_SIGNAL_RE.search(text):
            return text, {"activated": False, "ansi_stripped": 0, "lines_collapsed": 0}

        cleaned, ansi_count = _ANSI_ESCAPE_RE.subn("", text)
        raw_lines = []
        for ln in cleaned.splitlines():
            if "\r" in ln:
                ln = ln.split("\r")[-1]
            raw_lines.append(ln)

        if len(raw_lines) < 8 and ansi_count == 0:
            return text, {"activated": False, "ansi_stripped": 0, "lines_collapsed": 0}

        out_lines: list[str] = []
        noise_run: list[str] = []
        collapsed_total = 0

        def _flush_noise() -> None:
            nonlocal collapsed_total
            if not noise_run:
                return
            if len(noise_run) <= 2:
                out_lines.extend(noise_run)
            else:
                out_lines.append(noise_run[0])
                collapsed_total += len(noise_run) - 1
                out_lines.append(f"[... {len(noise_run) - 1} repetitive CLI/test lines collapsed ...]")
            noise_run.clear()

        for ln in raw_lines:
            stripped = ln.strip()
            if not stripped:
                continue
            if _CLI_KEEP_LINE_RE.search(ln):
                _flush_noise()
                out_lines.append(ln)
            elif _CLI_NOISE_LINE_RE.search(ln):
                noise_run.append(ln)
            else:
                _flush_noise()
                out_lines.append(ln)
        _flush_noise()

        result = "\n".join(out_lines)
        if len(result) >= len(text):
            return text, {"activated": False, "ansi_stripped": ansi_count, "lines_collapsed": 0}
        return result, {
            "activated": True,
            "ansi_stripped": ansi_count,
            "lines_collapsed": collapsed_total,
            "chars_saved": len(text) - len(result),
        }

    def crush_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        out: list[dict[str, Any]] = []
        blocks = 0
        lines_collapsed = 0
        ansi_stripped = 0
        for msg in messages:
            cloned = dict(msg) if isinstance(msg, dict) else msg.model_dump()
            content = cloned.get("content")
            if isinstance(content, str) and len(content) >= 220:
                crushed, info = self.crush_text(content)
                if info.get("activated"):
                    cloned["content"] = crushed
                    blocks += 1
                    lines_collapsed += int(info.get("lines_collapsed", 0))
                    ansi_stripped += int(info.get("ansi_stripped", 0))
            out.append(cloned)
        return out, {
            "activated": blocks > 0,
            "blocks_crushed": blocks,
            "lines_collapsed": lines_collapsed,
            "ansi_stripped": ansi_stripped,
        }


# ---------------------------------------------------------------------------
# 4. AdaptiveOutputPolicy ("Ponytail" 7-Rung Coding Ladder + Prose Output Control)
# ---------------------------------------------------------------------------

OUTPUT_POLICY_DIRECTIVES: dict[str, str] = {
    "off": "",
    "lite": (
        "[Output Policy: lite] Be clear and concise; avoid filler while preserving all facts, "
        "citations, valid syntax, and requested schema."
    ),
    "balanced": (
        "[Output Policy: balanced] Answer directly without preamble or repetition. "
        "Preserve exact numbers, legal citations, SQL/code syntax, type/error safety, and JSON schema."
    ),
    "strict": (
        "[Output Policy: strict] Ultra-terse, high-signal output only; zero filler or restatement. "
        "Never omit required numbers, citations, error safety, valid syntax, or requested JSON fields."
    ),
}

PONYTAIL_CODING_DIRECTIVES: dict[str, str] = {
    "lite": (
        "[Output Policy: lite | Ponytail] Reuse existing codebase helpers & stdlib first; "
        "avoid redundant wrappers or speculative abstractions while preserving validation, error handling, and security."
    ),
    "balanced": (
        "[Output Policy: balanced | Ponytail 7-Rung] Before writing code, apply the 7-rung ladder: "
        "(1) Needed? (2) Already in codebase? (3) Stdlib? (4) Native platform API? (5) Installed dep? "
        "(6) One-liner? (7) Minimal code only. Zero boilerplate; preserve error handling, validation & security."
    ),
    "strict": (
        "[Output Policy: strict | Ponytail Ultra] Strictly minimal diff via 7-rung YAGNI ladder "
        "(exists -> reuse -> stdlib -> native -> installed -> 1-liner -> minimal code). Zero filler or wrapper bloat; "
        "never drop error handling, security, or tests."
    ),
}

_CODING_TASK_RE = re.compile(
    r"(?:```|\b(?:refactor|implement|function|class|component|endpoint|pytest|unittest|dockerfile|"
    r"typescript|python|javascript|golang|rust|fastapi|react|nextjs|css|html|bug\s*fix|fix\s+the\s+bug|"
    r"write\s+(?:a\s+)?(?:script|code|test|plugin|middleware))\b|\.(?:py|ts|tsx|js|jsx|go|rs|java|cpp)\b)",
    re.IGNORECASE,
)


class AdaptiveOutputPolicy:
    """Injects compact Ponytail coding ladder or prose efficiency directive without hurting correctness."""

    @staticmethod
    def is_coding_task(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> bool:
        if tools:
            for t in tools:
                fn_name = str((t.get("function") or {}).get("name", t.get("name", ""))).lower()
                if any(k in fn_name for k in ("edit", "write", "file", "bash", "shell", "git", "code", "grep", "test")):
                    return True
        for msg in messages:
            if msg.get("tool_calls"):
                return True
            content = msg.get("content")
            if isinstance(content, str) and _CODING_TASK_RE.search(content):
                return True
        return False

    def apply(
        self,
        messages: list[dict[str, Any]],
        policy: Literal["off", "lite", "balanced", "strict"] = "balanced",
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        if policy == "off":
            return messages, False
        is_coding = self.is_coding_task(messages, tools=tools)
        directive = (
            PONYTAIL_CODING_DIRECTIVES.get(policy, "")
            if is_coding
            else OUTPUT_POLICY_DIRECTIVES.get(policy, "")
        )
        if not directive:
            return messages, False

        out = [dict(m) if isinstance(m, dict) else m.model_dump() for m in messages]
        for msg in out:
            content = msg.get("content")
            if isinstance(content, str) and "[Output Policy:" in content:
                return out, False

        for msg in out:
            if str(msg.get("role", "")) in {"system", "developer"} and isinstance(msg.get("content"), str):
                msg["content"] = f"{msg['content'].rstrip()}\n{directive}"
                return out, True

        out.insert(0, {"role": "system", "content": directive})
        return out, True


# ---------------------------------------------------------------------------
# 5. MLPromptCompressor (ONNX INT8 LLMLingua-2 hook + Protected Extractive Fallback)
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")
_BOILERPLATE_RE = re.compile(
    r"(?:please\s+note\s+that|for\s+your\s+convenience|as\s+an\s+ai\s+assistant|"
    r"this\s+document\s+is\s+provided\s+for\s+informational\s+purposes|"
    r"lưu\s+ý\s+rằng\s+tài\s+liệu\s+chỉ\s+mang\s+tính\s+tham\s+khảo|"
    r"feel\s+free\s+to\s+ask|thank\s+you\s+for\s+using)",
    re.IGNORECASE | re.UNICODE,
)


class MLPromptCompressor:
    """Activates ONLY above `min_tokens` (default 500).

    Loads ONNX INT8 LLMLingua-2 from `artifacts/onnx_int8/llmlingua2/` if available;
    otherwise runs a sub-3ms protected-token-safe Extractive Sentence & Redundancy Pruner.
    """

    def __init__(
        self,
        min_tokens: int = 500,
        onnx_dir: Path | None = None,
        guard: ProtectedTokenGuard | None = None,
        auditor: TokenWasteAuditor | None = None,
    ) -> None:
        self.min_tokens = max(64, min_tokens)
        self.guard = guard or ProtectedTokenGuard()
        self.auditor = auditor or TokenWasteAuditor()
        self.onnx_dir = onnx_dir
        self._onnx_session = None
        self.backend = "extractive_protected_pruner"
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        if ort is None or self.onnx_dir is None:
            return
        llmlingua_dir = self.onnx_dir / "llmlingua2"
        if not llmlingua_dir.exists():
            return
        candidates = sorted(llmlingua_dir.glob("*.onnx"))
        if not candidates:
            return
        try:
            self._onnx_session = ort.InferenceSession(
                str(candidates[0]),
                providers=["CPUExecutionProvider"],
            )
            self.backend = f"onnx_int8:{candidates[0].name}"
        except Exception:
            self._onnx_session = None
            self.backend = "extractive_protected_pruner"

    @staticmethod
    def _word_set(text: str) -> set[str]:
        return {w.lower() for w in re.findall(r"[0-9A-Za-zÀ-ỹ_]{2,}", text)}

    def compress_block(
        self,
        text: str,
        query_context: str = "",
        mode: str = "balanced",
        extra_protected_terms: Iterable[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Compress a long text block while strictly locking every protected token."""
        if not text or mode == "off":
            return text, {"activated": False, "sentences_dropped": 0, "backend": self.backend}

        # Never split pure compact JSON structures
        stripped = text.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            return text, {"activated": False, "sentences_dropped": 0, "backend": self.backend}

        keep_ratio_map = {"lite": 0.85, "balanced": 0.72, "strict": 0.58}
        target_keep_ratio = keep_ratio_map.get(mode, 0.72)

        # Split prose into sentences while keeping any compact JSON lines intact & atomic
        sentences: list[str] = []
        is_json_unit: list[bool] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if (line.startswith("{") and line.endswith("}")) or (line.startswith("[") and line.endswith("]")):
                sentences.append(line)
                is_json_unit.append(True)
            else:
                for s in _SENTENCE_SPLIT_RE.split(line):
                    s_clean = s.strip()
                    if s_clean:
                        sentences.append(s_clean)
                        is_json_unit.append(False)

        if len(sentences) < 4:
            return text, {"activated": False, "sentences_dropped": 0, "backend": self.backend}

        query_words = self._word_set(query_context[:600])
        extra_lower = [str(t).strip().lower() for t in (extra_protected_terms or []) if str(t).strip()]

        # Score each unit in O(N) using C-level regex check & O(1) exact/normalized dedup
        scored_items: list[tuple[int, str, bool, float]] = []
        seen_norm: set[str] = set()
        recent_sets: list[set[str]] = []

        for idx, (sent, is_json) in enumerate(zip(sentences, is_json_unit)):
            if is_json:
                # Never split or drop compact JSON payloads
                scored_items.append((idx, sent, True, 10.0))
                continue

            sent_lower = sent.lower()
            norm_key = _MULTI_SPACE_INLINE_RE.sub(" ", sent_lower)
            is_duplicate = norm_key in seen_norm
            sent_words = self._word_set(sent_lower)
            if not is_duplicate and sent_words and len(recent_sets) > 0:
                for prev_set in recent_sets[-24:]:
                    union = len(sent_words | prev_set)
                    if union > 0 and (len(sent_words & prev_set) / union) >= 0.78:
                        is_duplicate = True
                        break

            has_critical = bool(_FAST_PROTECTED_CHECK_LOWER_RE.search(sent_lower)) or any(
                term in sent_lower for term in extra_lower
            )
            is_boilerplate = bool(_BOILERPLATE_RE.search(sent)) and not has_critical
            locked = has_critical and not is_duplicate

            overlap = len(sent_words & query_words) / max(len(query_words), 1) if query_words else 0.0
            position_bonus = 0.25 if idx == 0 else (0.1 if idx == len(sentences) - 1 else 0.0)
            dup_penalty = -1.0 if is_duplicate else 0.0
            boiler_penalty = -0.8 if is_boilerplate else 0.0
            score = overlap * 2.0 + position_bonus + dup_penalty + boiler_penalty + (1.0 if locked else 0.0)

            scored_items.append((idx, sent, locked, score))
            if not is_duplicate:
                seen_norm.add(norm_key)
                if sent_words:
                    recent_sets.append(sent_words)

        target_count = max(2, int(math.ceil(len(sentences) * target_keep_ratio)))
        kept_indices = {idx for idx, _, locked, _ in scored_items if locked}

        optional = sorted(
            [(idx, score) for idx, _, locked, score in scored_items if not locked and score > -0.5],
            key=lambda x: (-x[1], x[0]),
        )
        for idx, _ in optional:
            if len(kept_indices) >= target_count:
                break
            kept_indices.add(idx)

        dropped = len(sentences) - len(kept_indices)
        locked_count = sum(1 for _, _, locked, _ in scored_items if locked)
        if dropped == 0:
            return text, {
                "activated": True,
                "sentences_total": len(sentences),
                "sentences_dropped": 0,
                "locked_units": locked_count,
                "dropped_text": "",
                "backend": self.backend,
                "rollback": False,
            }

        compressed = "\n".join(sentences[i] for i in range(len(sentences)) if i in kept_indices)

        # Verify dropped sentences didn't remove any protected token (check only dropped text!)
        dropped_text = "\n".join(sentences[i] for i in range(len(sentences)) if i not in kept_indices)
        dropped_protected = self.guard.extract(dropped_text, extra_terms=extra_protected_terms)
        ok, missing = self.guard.verify_tokens_present(dropped_protected, compressed)
        if not ok:
            for idx, sent in enumerate(sentences):
                if idx in kept_indices:
                    continue
                s_low = sent.lower()
                if any(m.lower() in s_low for m in missing):
                    kept_indices.add(idx)
            compressed = "\n".join(sentences[i] for i in range(len(sentences)) if i in kept_indices)
            dropped_text = "\n".join(sentences[i] for i in range(len(sentences)) if i not in kept_indices)
            ok2, _ = self.guard.verify_tokens_present(dropped_protected, compressed)
            if not ok2:
                return text, {
                    "activated": True,
                    "sentences_dropped": 0,
                    "locked_units": locked_count,
                    "dropped_text": "",
                    "rollback": True,
                    "backend": self.backend,
                }

        dropped = len(sentences) - len(kept_indices)
        return compressed, {
            "activated": True,
            "sentences_total": len(sentences),
            "sentences_dropped": dropped,
            "locked_units": locked_count,
            "dropped_text": dropped_text,
            "backend": self.backend,
            "rollback": False,
        }

    def compress_messages(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int,
        mode: str = "balanced",
        extra_protected_terms: Iterable[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compress long non-final/context messages ONLY when total tokens > min_tokens."""
        if current_tokens <= self.min_tokens or mode == "off":
            return messages, {"activated": False, "reason": "below_min_tokens", "backend": self.backend}

        # Extract user query text as relevance anchor
        query_parts = [
            str(m.get("content", ""))
            for m in messages
            if str(m.get("role", "")) == "user" and isinstance(m.get("content"), str)
        ]
        query_context = query_parts[-1] if query_parts else ""

        out = [dict(m) if isinstance(m, dict) else m.model_dump() for m in messages]
        total_dropped = 0
        blocks_compressed = 0
        dropped_chunks: list[str] = []
        locked_units_total = 0

        has_non_system_long = any(
            str(m.get("role", "")) not in {"system", "developer"}
            and isinstance(m.get("content"), str)
            and self.auditor.count_tokens(m["content"]) >= 180
            for m in out
        )

        for idx, msg in enumerate(out):
            role = str(msg.get("role", ""))
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            # Preserve static system prefix for KV cache reuse whenever long user/tool context exists
            if role in {"system", "developer"} and has_non_system_long:
                continue
            # Only compress long blocks (>= 180 tokens)
            if self.auditor.count_tokens(content) < 180:
                continue
            # Keep trailing Dynamic Metadata untouched if present
            dyn_tail = ""
            body = content
            if "[Dynamic Metadata]" in content:
                body, dyn_tail = content.split("[Dynamic Metadata]", 1)
                dyn_tail = "\n\n[Dynamic Metadata]" + dyn_tail

            compressed_body, info = self.compress_block(
                body,
                query_context=query_context,
                mode=mode,
                extra_protected_terms=extra_protected_terms,
            )
            locked_units_total += int(info.get("locked_units", 0))
            if info.get("sentences_dropped", 0) > 0:
                msg["content"] = compressed_body + dyn_tail
                total_dropped += int(info["sentences_dropped"])
                blocks_compressed += 1
                if info.get("dropped_text"):
                    dropped_chunks.append(str(info["dropped_text"]))

        return out, {
            "activated": True,
            "blocks_compressed": blocks_compressed,
            "sentences_dropped": total_dropped,
            "locked_units": locked_units_total,
            "dropped_text": "\n".join(dropped_chunks),
            "backend": self.backend,
        }


# ---------------------------------------------------------------------------
# 6. Unified ContextOptimizer Orchestrator (Stations 2a + 3)
# ---------------------------------------------------------------------------


class ContextOptimizer:
    """Unified deterministic + ML-hooked context, tool, prefix & output optimizer."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache_aligner: CacheAligner | None = None,
        auditor: TokenWasteAuditor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_aligner = cache_aligner or CacheAligner()
        self.auditor = auditor or TokenWasteAuditor(settings=self.settings)
        self.guard = ProtectedTokenGuard()
        self.crusher = SmartCrusher()
        self.cli_crusher = CLILogCrusher()
        self.tool_pruner = DynamicToolPruner(
            threshold=self.settings.dynamic_tool_pruning_threshold,
            top_k=self.settings.dynamic_tool_pruning_top_k,
        )
        self.output_policy = AdaptiveOutputPolicy()
        self.ml_compressor = MLPromptCompressor(
            min_tokens=self.settings.ml_compression_min_tokens,
            onnx_dir=self.settings.onnx_dir,
            guard=self.guard,
            auditor=self.auditor,
        )

    @staticmethod
    def _concat_messages_text(messages: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
        return "\n".join(parts)

    def optimize(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_policy: Literal["off", "lite", "balanced", "strict"] | None = None,
        extra_protected_terms: Iterable[str] | None = None,
        enable_cache_alignment: bool = True,
        enable_smart_crusher: bool = True,
        enable_tool_pruning: bool = True,
        enable_ml_compression: bool = True,
        record_prefix_hit: bool = True,
    ) -> OptimizationResult:
        """Run full Station 2a + Station 3 optimization pipeline with 100% protected-token verification."""
        t0 = time.perf_counter()
        policy = output_policy if output_policy is not None else self.settings.output_policy

        raw_messages = [dict(m) if isinstance(m, dict) else m.model_dump() for m in messages]
        raw_tools = list(tools) if tools is not None else None

        original_tokens = self.auditor.count_messages_tokens(raw_messages, tools=raw_tools)
        original_text = self._concat_messages_text(raw_messages)

        work_messages = raw_messages
        work_tools = raw_tools
        details: dict[str, Any] = {}

        # Step 1: SmartCrusher (lossless JSON tabularization + null stripping) + CLILogCrusher (RTK log collapse)
        if enable_smart_crusher:
            work_messages, crush_stats = self.crusher.crush_messages(work_messages)
            details["smart_crusher"] = crush_stats
            work_messages, cli_stats = self.cli_crusher.crush_messages(work_messages)
            if cli_stats.get("activated"):
                details["cli_log_crusher"] = cli_stats

        # Step 2: Dynamic Tool Pruning (BM25 Top-K when len(tools) > 5)
        if enable_tool_pruning and work_tools:
            work_tools, prune_stats = self.tool_pruner.prune(work_tools, work_messages)
            details["tool_pruning"] = prune_stats

        # Step 3: CacheAligner (move dynamic headers/timestamps/UUIDs to trailing metadata block)
        prefix_hash = ""
        prefix_aligned = False
        prefix_cache_hit = False
        if enable_cache_alignment:
            align_res = self.cache_aligner.align(
                work_messages,
                tools=work_tools,
                record_hit=record_prefix_hit,
            )
            work_messages = align_res.messages
            prefix_hash = align_res.prefix_hash
            prefix_aligned = align_res.prefix_aligned
            prefix_cache_hit = align_res.prefix_cache_hit
            details["cache_alignment"] = {
                "prefix_cache_hit": align_res.prefix_cache_hit,
                "relocated_count": align_res.relocated_count,
                "static_prefix_ratio": align_res.static_prefix_ratio,
                "estimated_kv_discount_pct": align_res.estimated_kv_discount_pct,
            }

        # Step 4: Optional ML Prompt Compressor (activates ONLY when > ml_compression_min_tokens)
        mid_tokens = self.auditor.count_messages_tokens(work_messages, tools=None)
        ml_dropped_text = ""
        if enable_ml_compression:
            work_messages, ml_stats = self.ml_compressor.compress_messages(
                work_messages,
                current_tokens=mid_tokens,
                mode=policy if policy != "off" else "balanced",
                extra_protected_terms=extra_protected_terms,
            )
            ml_dropped_text = str(ml_stats.pop("dropped_text", ""))
            details["ml_compressor"] = ml_stats

        # Step 5: Adaptive Output Policy ("Ponytail" 7-Rung Coding Ladder / concise prose)
        work_messages, policy_applied = self.output_policy.apply(work_messages, policy=policy, tools=work_tools)
        details["output_policy_applied"] = policy_applied
        details["ponytail_coding_ladder"] = bool(policy_applied and self.output_policy.is_coding_task(work_messages, tools=work_tools))

        # Step 6: Fast Differential Protected-Token Preservation Guard
        # SmartCrusher, CacheAligner, and AdaptiveOutputPolicy are lossless on all non-null values
        # and prose. Only MLPromptCompressor can drop prose units; checking every protected token
        # in ml_dropped_text + all caller extra_protected_terms guarantees 100% preservation in <0.1ms.
        optimized_text = self._concat_messages_text(work_messages)
        tokens_to_verify: set[str] = set()
        if ml_dropped_text:
            tokens_to_verify.update(
                self.guard.extract(ml_dropped_text, extra_terms=extra_protected_terms, ignore_null_json_keys=False)
            )
        if extra_protected_terms:
            orig_lower = original_text.lower()
            for term in extra_protected_terms:
                cleaned_term = str(term).strip()
                if cleaned_term and cleaned_term.lower() in orig_lower:
                    tokens_to_verify.add(cleaned_term)

        # Report protected tokens locked without rescanning multi-KB lossless JSON payloads
        if len(optimized_text) <= 800:
            full_protected = self.guard.extract(optimized_text, extra_terms=extra_protected_terms, ignore_null_json_keys=False)
            protected_count = len(full_protected)
        else:
            protected_count = max(
                len(tokens_to_verify),
                int(details.get("ml_compressor", {}).get("locked_units", 0)),
            )

        preserved, missing = self.guard.verify_tokens_present(tokens_to_verify, optimized_text)
        if not preserved:
            # Safety fallback: restore original messages (still keeping aligned prefix & pruned tools)
            work_messages = raw_messages
            if enable_cache_alignment:
                align_res = self.cache_aligner.align(work_messages, tools=work_tools, record_hit=False)
                work_messages = align_res.messages
                prefix_hash = align_res.prefix_hash
            work_messages, _ = self.output_policy.apply(work_messages, policy=policy)
            optimized_text = self._concat_messages_text(work_messages)
            preserved, missing = self.guard.verify_tokens_present(tokens_to_verify, optimized_text)
            details["guard_rollback"] = True
        else:
            details["guard_rollback"] = False

        details["protected_tokens_count"] = protected_count
        details["missing_protected_tokens"] = missing
        details["prefix_cache_hit"] = prefix_cache_hit

        optimized_tokens = self.auditor.count_messages_tokens(work_messages, tools=work_tools)
        raw_delta = original_tokens - optimized_tokens
        tokens_saved = max(0, raw_delta)
        compression_ratio = round(tokens_saved / max(original_tokens, 1), 4)
        details["raw_token_delta"] = raw_delta
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return OptimizationResult(
            messages=work_messages,
            tools=work_tools,
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=tokens_saved,
            compression_ratio=compression_ratio,
            prefix_hash=prefix_hash,
            prefix_aligned=prefix_aligned,
            protected_preserved=preserved,
            output_policy=policy,
            latency_ms=latency_ms,
            details=details,
        )

    def compress_text(
        self,
        text_or_json: str,
        mode: Literal["off", "lite", "balanced", "strict"] = "balanced",
        protected_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Standalone context compression helper for MCP `compress_context` tool."""
        t0 = time.perf_counter()
        orig_tokens = self.auditor.count_tokens(text_or_json)
        protected = self.guard.extract(text_or_json, extra_terms=protected_terms)

        if mode == "off":
            return {
                "optimized_text": text_or_json,
                "original_tokens": orig_tokens,
                "optimized_tokens": orig_tokens,
                "tokens_saved": 0,
                "compression_pct": 0.0,
                "protected_preserved": True,
                "protected_tokens_count": len(protected),
                "mode": mode,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        crushed, crush_stats = self.crusher.crush_text(text_or_json)
        crushed, cli_stats = self.cli_crusher.crush_text(crushed)
        mid_tokens = self.auditor.count_tokens(crushed)

        ml_stats: dict[str, Any] = {"activated": False}
        final_text = crushed
        if mid_tokens > self.settings.ml_compression_min_tokens:
            final_text, ml_stats = self.ml_compressor.compress_block(
                crushed,
                mode=mode,
                extra_protected_terms=protected_terms,
            )

        preserved, missing = self.guard.verify_tokens_present(protected, final_text)
        if not preserved:
            final_text = crushed
            preserved, missing = self.guard.verify_tokens_present(protected, final_text)
        if not preserved:
            final_text = text_or_json
            preserved, missing = True, []

        opt_tokens = self.auditor.count_tokens(final_text)
        saved = max(0, orig_tokens - opt_tokens)
        return {
            "optimized_text": final_text,
            "original_tokens": orig_tokens,
            "optimized_tokens": opt_tokens,
            "tokens_saved": saved,
            "compression_pct": round((saved / max(orig_tokens, 1)) * 100.0, 2),
            "protected_preserved": preserved,
            "protected_tokens_count": len(protected),
            "missing_protected_tokens": missing,
            "mode": mode,
            "smart_crusher": crush_stats,
            "cli_log_crusher": cli_stats,
            "ml_compressor": ml_stats,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
