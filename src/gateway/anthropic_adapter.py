"""Anthropic Messages API (`/v1/messages`) Adapter for Drop-In Claude Code Compatibility.

Translates:
  - Anthropic Messages request -> Canonical OpenAI Chat Completions request
  - OpenAI Chat Completion response -> Anthropic Message response
  - OpenAI SSE token stream -> Anthropic SSE event stream:
      message_start -> content_block_start -> content_block_delta*
      -> content_block_stop -> message_delta -> message_stop
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Callable


_FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def _flatten_anthropic_system(system_field: Any) -> str:
    if isinstance(system_field, str):
        return system_field
    if isinstance(system_field, list):
        parts: list[str] = []
        for block in system_field:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return ""


def anthropic_to_openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic `/v1/messages` payload into canonical OpenAI format."""
    openai_messages: list[dict[str, Any]] = []

    system_text = _flatten_anthropic_system(payload.get("system"))
    if system_text:
        openai_messages.append({"role": "system", "content": system_text})

    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user"))
        content = msg.get("content")

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            openai_messages.append({"role": role, "content": str(content or "")})
            continue

        # Process Anthropic content blocks: text, tool_use (assistant), tool_result (user)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name", "")),
                            "arguments": json.dumps(
                                block.get("input") or {}, ensure_ascii=False
                            ),
                        },
                    }
                )
            elif btype == "tool_result":
                raw_tr = block.get("content", "")
                if isinstance(raw_tr, list):
                    raw_tr = "\n".join(
                        str(item.get("text", ""))
                        for item in raw_tr
                        if isinstance(item, dict)
                    )
                elif not isinstance(raw_tr, str):
                    raw_tr = json.dumps(raw_tr, ensure_ascii=False)
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id", "")),
                        "content": raw_tr,
                    }
                )

        if tool_results:
            openai_messages.extend(tool_results)
        if text_parts or tool_calls:
            entry: dict[str, Any] = {
                "role": role,
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            openai_messages.append(entry)

    openai_req: dict[str, Any] = {
        "model": payload.get("model") or "neurogate-auto",
        "messages": openai_messages,
        "max_tokens": payload.get("max_tokens", 1024),
        "stream": bool(payload.get("stream", False)),
    }

    if payload.get("temperature") is not None:
        openai_req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        openai_req["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        openai_req["stop"] = payload["stop_sequences"]
    if payload.get("metadata"):
        openai_req["metadata"] = payload["metadata"]

    # Translate Anthropic tool schemas -> OpenAI function tools
    if isinstance(payload.get("tools"), list) and payload["tools"]:
        openai_tools: list[dict[str, Any]] = []
        for tool in payload["tools"]:
            if not isinstance(tool, dict):
                continue
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(tool.get("name", "")),
                        "description": str(tool.get("description", "")),
                        "parameters": tool.get("input_schema")
                        or {"type": "object", "properties": {}},
                    },
                }
            )
        openai_req["tools"] = openai_tools

    # Translate Anthropic tool_choice -> OpenAI tool_choice
    tc = payload.get("tool_choice")
    if isinstance(tc, dict):
        tc_type = tc.get("type")
        if tc_type == "auto":
            openai_req["tool_choice"] = "auto"
        elif tc_type == "any":
            openai_req["tool_choice"] = "required"
        elif tc_type == "tool" and tc.get("name"):
            openai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": tc["name"]},
            }

    return openai_req


def openai_to_anthropic_response(
    openai_response: dict[str, Any],
    requested_model: str | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI chat completion response into Anthropic Messages format."""
    choices = openai_response.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    finish_reason = str(choice.get("finish_reason") or "stop")

    content_blocks: list[dict[str, Any]] = []
    text_content = message.get("content")
    if isinstance(text_content, str) and text_content:
        content_blocks.append({"type": "text", "text": text_content})

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_input = {"raw_arguments": raw_args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name", "")),
                "input": parsed_input if isinstance(parsed_input, dict) else {"value": parsed_input},
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = openai_response.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))

    raw_id = str(openai_response.get("id") or uuid.uuid4().hex[:12])
    msg_id = raw_id if raw_id.startswith("msg_") else f"msg_{raw_id.replace('chatcmpl-', '')}"

    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": requested_model or openai_response.get("model") or "neurogate-auto",
        "content": content_blocks,
        "stop_reason": _FINISH_REASON_MAP.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def openai_sse_to_anthropic_sse(
    openai_stream: AsyncIterator[str],
    model: str,
    input_tokens: int = 0,
    rehydrate_fn: Callable[[str], str] | None = None,
    rehydrate_flush_fn: Callable[[], str] | None = None,
) -> AsyncIterator[str]:
    """Convert an OpenAI SSE token stream into a compliant Anthropic Messages SSE stream."""
    msg_id = f"msg_ng_{uuid.uuid4().hex[:12]}"
    output_tokens = 0
    stop_reason = "end_turn"
    text_block_started = False
    active_block_index = 0
    tool_blocks: dict[int, dict[str, Any]] = {}

    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )

    async for raw_line in openai_stream:
        for line in raw_line.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                output_tokens = int(usage["completion_tokens"])

            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue

            choice0 = choices[0]
            delta = choice0.get("delta") or {}
            fr = choice0.get("finish_reason")
            if fr:
                stop_reason = _FINISH_REASON_MAP.get(str(fr), "end_turn")

            # Text delta (supports stateful streaming PII rehydrator that may buffer partial placeholders)
            text_delta = delta.get("content")
            if isinstance(text_delta, str) and text_delta:
                if rehydrate_fn is not None:
                    text_delta = rehydrate_fn(text_delta)
                if text_delta:
                    if not text_block_started:
                        yield _sse_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": active_block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                        text_block_started = True
                    output_tokens += max(1, len(text_delta.split()))
                    yield _sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": active_block_index,
                            "delta": {"type": "text_delta", "text": text_delta},
                        },
                    )

            # Tool call deltas
            for tc_delta in delta.get("tool_calls") or []:
                if not isinstance(tc_delta, dict):
                    continue
                tc_idx = int(tc_delta.get("index", 0))
                fn = tc_delta.get("function") or {}
                if tc_idx not in tool_blocks:
                    if rehydrate_flush_fn is not None:
                        flushed_pre_tool = rehydrate_flush_fn()
                        if flushed_pre_tool:
                            if not text_block_started:
                                yield _sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": active_block_index,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                )
                                text_block_started = True
                            output_tokens += max(1, len(flushed_pre_tool.split()))
                            yield _sse_event(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_index,
                                    "delta": {"type": "text_delta", "text": flushed_pre_tool},
                                },
                            )
                    if text_block_started:
                        yield _sse_event(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": active_block_index},
                        )
                        text_block_started = False
                        active_block_index += 1
                    block_idx = active_block_index + len(tool_blocks)
                    tool_blocks[tc_idx] = {"block_idx": block_idx}
                    yield _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": str(tc_delta.get("id") or f"toolu_{uuid.uuid4().hex[:10]}"),
                                "name": str(fn.get("name", "")),
                                "input": {},
                            },
                        },
                    )
                partial_json = fn.get("arguments")
                if isinstance(partial_json, str) and partial_json:
                    output_tokens += max(1, len(partial_json.split()))
                    yield _sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": tool_blocks[tc_idx]["block_idx"],
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": partial_json,
                            },
                        },
                    )

    # Flush any buffered PII rehydrator remainder before closing the text block
    if rehydrate_flush_fn is not None:
        flushed_tail = rehydrate_flush_fn()
        if flushed_tail:
            if not text_block_started:
                yield _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": active_block_index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
                text_block_started = True
            output_tokens += max(1, len(flushed_tail.split()))
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": active_block_index,
                    "delta": {"type": "text_delta", "text": flushed_tail},
                },
            )

    if text_block_started:
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": active_block_index},
        )
    elif not tool_blocks:
        # Emit an empty text block so Anthropic clients always receive valid block lifecycle
        yield _sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        )
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": 0},
        )

    for info in tool_blocks.values():
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": info["block_idx"]},
        )

    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# Reverse Translation: OpenAI Request -> Native Anthropic Upstream API
# ---------------------------------------------------------------------------

_ANTHROPIC_STOP_TO_OPENAI = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def openai_to_anthropic_request(
    openai_payload: dict[str, Any],
    model: str,
    *,
    stream: bool = False,
) -> dict[str, Any]:
    """Translate a canonical OpenAI chat request into native Anthropic `/v1/messages` JSON."""
    system_parts: list[str] = []
    anth_messages: list[dict[str, Any]] = []

    for msg in openai_payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        content = msg.get("content")
        text_content = ""
        if isinstance(content, str):
            text_content = content
        elif isinstance(content, list):
            text_content = "\n".join(
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )

        if role == "system":
            if text_content:
                system_parts.append(text_content)
            continue

        if role == "tool":
            anth_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": str(msg.get("tool_call_id") or "tool_call"),
                            "content": text_content,
                        }
                    ],
                }
            )
            continue

        if role == "assistant" and msg.get("tool_calls"):
            blocks: list[dict[str, Any]] = []
            if text_content:
                blocks.append({"type": "text", "text": text_content})
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_in = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_in = {"raw": raw_args}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:10]}"),
                        "name": str(fn.get("name", "")),
                        "input": parsed_in if isinstance(parsed_in, dict) else {"value": parsed_in},
                    }
                )
            anth_messages.append({"role": "assistant", "content": blocks})
            continue

        mapped_role = "assistant" if role == "assistant" else "user"
        anth_messages.append({"role": mapped_role, "content": text_content or " "})

    if not anth_messages:
        anth_messages = [{"role": "user", "content": "Hello"}]

    body: dict[str, Any] = {
        "model": model,
        "max_tokens": int(openai_payload.get("max_tokens") or openai_payload.get("max_completion_tokens") or 1024),
        "messages": anth_messages,
        "stream": stream,
    }
    if system_parts:
        body["system"] = "\n\n".join(system_parts)
    if openai_payload.get("temperature") is not None:
        body["temperature"] = openai_payload["temperature"]
    if openai_payload.get("top_p") is not None:
        body["top_p"] = openai_payload["top_p"]
    if openai_payload.get("stop"):
        stop_v = openai_payload["stop"]
        body["stop_sequences"] = [stop_v] if isinstance(stop_v, str) else list(stop_v)

    if isinstance(openai_payload.get("tools"), list) and openai_payload["tools"]:
        anth_tools = []
        for t in openai_payload["tools"]:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            anth_tools.append(
                {
                    "name": str(fn.get("name", "")),
                    "description": str(fn.get("description", "")),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        if anth_tools:
            body["tools"] = anth_tools

    return body


def anthropic_to_openai_response(
    anth_response: dict[str, Any],
    model: str | None = None,
) -> dict[str, Any]:
    """Translate a native Anthropic `/v1/messages` response back into OpenAI chat completion format."""
    import time as _time

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in anth_response.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name", "")),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                }
            )

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else (None if tool_calls else ""),
    }
    if tool_calls:
        msg["tool_calls"] = tool_calls

    stop_reason = str(anth_response.get("stop_reason") or "end_turn")
    finish_reason = _ANTHROPIC_STOP_TO_OPENAI.get(stop_reason, "stop")
    usage = anth_response.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    cid = str(anth_response.get("id") or f"chatcmpl-anth-{uuid.uuid4().hex[:12]}")

    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(_time.time()),
        "model": model or str(anth_response.get("model") or "claude-sonnet-4-5"),
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
    }


async def anthropic_sse_to_openai_sse(
    anth_lines: AsyncIterator[str],
    model: str,
) -> AsyncIterator[str]:
    """Translate native Anthropic Messages SSE lines into canonical OpenAI SSE chunks."""
    import time as _time

    cid = f"chatcmpl-anth-{uuid.uuid4().hex[:12]}"
    created = int(_time.time())
    in_tok = 0
    out_tok = 0
    finish_reason = "stop"
    sent_role = False

    async for line in anth_lines:
        s = line.strip()
        if not s.startswith("data:"):
            continue
        raw = s[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "message_start":
            usage = (ev.get("message") or {}).get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            if not sent_role:
                sent_role = True
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        elif etype == "content_block_delta":
            delta = ev.get("delta") or {}
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                if not sent_role:
                    sent_role = True
                    role_c = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(role_c, ensure_ascii=False)}\n\n"
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": delta["text"]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        elif etype == "message_delta":
            usage = ev.get("usage") or {}
            if usage.get("output_tokens"):
                out_tok = int(usage["output_tokens"])
            sr = (ev.get("delta") or {}).get("stop_reason")
            if sr:
                finish_reason = _ANTHROPIC_STOP_TO_OPENAI.get(str(sr), "stop")

    stop_chunk: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if in_tok or out_tok:
        stop_chunk["usage"] = {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }
    yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"
