"""Comprehensive unit & performance tests for NeuroGate Config, Schemas, and Stations 2 & 3."""

from __future__ import annotations

import json
import threading
import time

import pytest

from src.config import ProviderTierConfig, Settings, get_settings
from src.control_plane.cache_aligner import CacheAligner
from src.control_plane.context_optimizer import (
    AdaptiveOutputPolicy,
    CLILogCrusher,
    ContextOptimizer,
    DynamicToolPruner,
    MLPromptCompressor,
    ProtectedTokenGuard,
    SmartCrusher,
)
from src.control_plane.schemas import (
    AuditRecord,
    ChatCompletionRequest,
    ChatMessage,
    GuardrailResult,
    OptimizationResult,
    PipelineResult,
    RouteDecision,
    StationTrace,
)
from src.control_plane.semantic_cache import SemanticCache
from src.control_plane.token_auditor import TokenWasteAuditor


# ---------------------------------------------------------------------------
# 1. Config & Schemas Tests
# ---------------------------------------------------------------------------

def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "8123")
    monkeypatch.setenv("DEPLOYMENT_PROFILE", "hybrid_gpu")
    monkeypatch.setenv("SPECSERVE_ENABLED", "true")
    monkeypatch.setenv("COST_QUALITY_BIAS", "0.75")
    monkeypatch.setenv("OUTPUT_POLICY", "strict")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-123")

    s = Settings.from_env()
    assert s.host == "127.0.0.1"
    assert s.port == 8123
    assert s.deployment_profile == "hybrid_gpu"
    assert s.specserve_enabled is True
    assert s.cost_quality_bias == 0.75
    assert s.output_policy == "strict"
    assert s.has_live_cloud_keys() is True
    assert "local_specserve" in s.provider_tiers
    assert "cheap_cloud" in s.provider_tiers
    assert "frontier_cloud" in s.provider_tiers
    assert "mock_provider" in s.provider_tiers
    assert isinstance(s.provider_tiers["local_specserve"], ProviderTierConfig)

    # Ensure runtime_summary never leaks API keys
    summary_str = json.dumps(s.runtime_summary())
    assert "sk-test-secret-123" not in summary_str

    # Cost estimation with KV cache discount
    full_cost = s.estimate_cost_usd(1_000_000, 0, "gpt-4o", cached_prefix_ratio=0.0)
    disc_cost = s.estimate_cost_usd(1_000_000, 0, "gpt-4o", cached_prefix_ratio=0.8, cached_input_discount=0.75)
    assert full_cost == pytest.approx(2.50, rel=1e-4)
    assert disc_cost < full_cost


def test_schemas_roundtrip_validation() -> None:
    req = ChatCompletionRequest(
        model="neurogate-auto",
        messages=[
            ChatMessage(role="system", content="You are a helper."),
            ChatMessage(role="user", content="Compute net_revenue"),
        ],
        temperature=0.2,
        stream=True,
        extra_body={"custom_flag": True},
    )
    assert req.messages[1].role == "user"
    assert req.stream is True

    gr = GuardrailResult(
        action="ALLOW",
        risk_score=0.02,
        direct_score=0.02,
        indirect_score=0.0,
        ood_score=0.05,
        flags=[],
        pii_map={"[PII_EMAIL_1]": "a@b.com"},
        latency_ms=1.2,
    )
    opt = OptimizationResult(
        messages=[{"role": "user", "content": "hi"}],
        original_tokens=50,
        optimized_tokens=30,
        tokens_saved=20,
        compression_ratio=0.4,
        prefix_hash="abc123",
        prefix_aligned=True,
        protected_preserved=True,
        output_policy="balanced",
        latency_ms=0.8,
    )
    route = RouteDecision(
        tier="cheap_cloud",
        action="LOCAL_ALLOW",
        difficulty_score=0.18,
        selected_provider="gemini",
        selected_model="gemini-2.5-flash-lite",
        estimated_cost_usd=0.0001,
        baseline_cost_usd=0.001,
        latency_ms=0.5,
        reason="conformal_low_difficulty",
    )
    pipe = PipelineResult(
        blocked=False,
        guardrail=gr,
        optimization=opt,
        route=route,
        traces=[StationTrace(station="guardrail", latency_ms=1.2, status="ok")],
        total_control_ms=2.5,
        request_id="req-001",
    )
    assert pipe.model_dump()["request_id"] == "req-001"

    audit = AuditRecord(
        request_id="req-001",
        timestamp="2026-12-31T08:00:00Z",
        endpoint="/v1/chat/completions",
        model_requested="neurogate-auto",
        model_routed="gemini-2.5-flash-lite",
        provider="gemini",
        tier="cheap_cloud",
        guardrail_action="ALLOW",
        tokens_in_raw=50,
        tokens_in_opt=30,
        tokens_saved=20,
        cache_hit=False,
        prefix_aligned=True,
        control_ms=2.5,
        upstream_ms=120.0,
        cost_usd=0.0001,
        baseline_cost_usd=0.001,
        cost_saved_usd=0.0009,
    )
    assert audit.cost_saved_usd == pytest.approx(0.0009)


# ---------------------------------------------------------------------------
# 2. Station 2a: CacheAligner Tests
# ---------------------------------------------------------------------------

def test_cache_aligner_keeps_static_prefix_byte_identical_across_turns() -> None:
    aligner = CacheAligner()
    turn1 = [
        {
            "role": "system",
            "content": (
                "Session ID: sess-aaa-001\n"
                "Request ID: 550e8400-e29b-41d4-a716-446655440000\n"
                "Current Time: 2026-12-31T10:00:00Z\n"
                "User ID: user_101\n"
                "You are QueryLens DuckDB SQL assistant. Only use gold_daily_sales."
            ),
        },
        {"role": "user", "content": "Trace ID: tr-001\nTính doanh thu năm 2018 từ gold_daily_sales"},
    ]
    turn2 = [
        {
            "role": "system",
            "content": (
                "Session ID: sess-bbb-002\n"
                "Request ID: 660e8400-e29b-41d4-a716-446655449999\n"
                "Current Time: 2026-12-31T10:05:42Z\n"
                "User ID: user_999\n"
                "You are QueryLens DuckDB SQL assistant. Only use gold_daily_sales."
            ),
        },
        {"role": "user", "content": "Trace ID: tr-002\nTop 5 danh mục từ gold_category_performance"},
    ]

    r1 = aligner.align(turn1)
    r2 = aligner.align(turn2)

    assert r1.prefix_aligned is True
    assert r1.relocated_count >= 5
    assert r1.prefix_cache_hit is False
    assert r2.prefix_cache_hit is True
    assert r1.prefix_hash == r2.prefix_hash
    assert len(r1.prefix_hash) == 64  # SHA-256 hex digest
    assert r1.messages[0]["content"] == r2.messages[0]["content"]
    assert "Session ID" not in r1.messages[0]["content"]
    assert "[Dynamic Metadata]" in r1.messages[-1]["content"]
    # Semantic year in user query must NOT be stripped
    assert "2018" in r1.messages[-1]["content"]
    assert r1.latency_ms < 5.0
    assert aligner.get_stats()["prefix_hit_rate"] == 0.5


# ---------------------------------------------------------------------------
# 3. Station 2b: SemanticCache Tests
# ---------------------------------------------------------------------------

def test_semantic_cache_l1_l2_and_safety_guards() -> None:
    cache = SemanticCache(threshold=0.90, max_entries=64, ttl_sec=60)
    resp = {"id": "cmpl-1", "choices": [{"message": {"role": "assistant", "content": "42"}}]}
    msgs = [{"role": "user", "content": "Tính tổng doanh thu thuần của các đơn hàng đã giao"}]

    assert cache.get(msgs, model="neurogate-auto").hit is False
    assert cache.set(msgs, resp, model="neurogate-auto") is True

    # L1 exact hit (with trailing whitespace/casing diff)
    l1 = cache.get(
        [{"role": "user", "content": "  tính tổng doanh thu thuần của các đơn hàng đã giao  "}],
        model="neurogate-auto",
    )
    assert l1.hit is True
    assert l1.level == "L1"
    assert l1.similarity == 1.0
    assert l1.latency_ms < 5.0

    # L2 near-duplicate paraphrase hit
    l2 = cache.get(
        [{"role": "user", "content": "Tính tổng doanh thu thuần của các đơn hàng đã giao?"}],
        model="neurogate-auto",
    )
    assert l2.hit is True
    assert l2.similarity >= 0.90
    assert l2.latency_ms < 5.0

    # Bypass when tools are provided
    tool_res = cache.get(msgs, model="neurogate-auto", tools=[{"type": "function", "function": {"name": "sql"}}])
    assert tool_res.hit is False
    assert tool_res.bypass_reason == "tools_present"

    # Bypass when Cache-Control: no-cache or X-NeuroGate-Cache-Bypass header is set
    hdr_res = cache.get(msgs, model="neurogate-auto", headers={"X-NeuroGate-Cache-Bypass": "true"})
    assert hdr_res.hit is False
    assert hdr_res.bypass_reason == "bypass_header"

    cc_res = cache.get(msgs, model="neurogate-auto", headers={"Cache-Control": "no-cache"})
    assert cc_res.hit is False
    assert cc_res.bypass_reason == "cache_control_no_cache"

    # Numeric citation mismatch must NOT false-hit L2
    cache.set(
        [{"role": "user", "content": "Quy định hợp đồng dân sự theo Điều 117 Bộ luật Dân sự 2015"}],
        {"choices": [{"message": {"content": "Dieu 117"}}]},
        model="neurogate-auto",
    )
    diff_num = cache.get(
        [{"role": "user", "content": "Quy định hợp đồng dân sự theo Điều 124 Bộ luật Dân sự 2015"}],
        model="neurogate-auto",
    )
    assert diff_num.hit is False


def test_semantic_cache_pii_isolation_and_ttl_and_threads() -> None:
    cache = SemanticCache(threshold=0.92, max_entries=32, ttl_sec=1)
    redacted_msgs = [{"role": "user", "content": "What is the contract status for [PII_EMAIL_1]?"}]

    cache.set(
        redacted_msgs,
        {"choices": [{"message": {"content": "Alice status"}}]},
        model="neurogate-auto",
        pii_map={"[PII_EMAIL_1]": "alice@corp.vn"},
    )

    # Same user PII -> HIT
    same_pii = cache.get(
        redacted_msgs,
        model="neurogate-auto",
        pii_map={"[PII_EMAIL_1]": "alice@corp.vn"},
    )
    assert same_pii.hit is True

    # Different underlying PII -> MUST MISS (prevents cross-user leakage!)
    diff_pii = cache.get(
        redacted_msgs,
        model="neurogate-auto",
        pii_map={"[PII_EMAIL_1]": "bob@corp.vn"},
    )
    assert diff_pii.hit is False

    # TTL expiry check
    time.sleep(1.05)
    expired = cache.get(
        redacted_msgs,
        model="neurogate-auto",
        pii_map={"[PII_EMAIL_1]": "alice@corp.vn"},
    )
    assert expired.hit is False

    # Thread safety stress check
    errors: list[Exception] = []

    def worker(wid: int) -> None:
        try:
            for i in range(15):
                m = [{"role": "user", "content": f"concurrent query {wid} item {i}"}]
                cache.set(m, {"id": f"{wid}-{i}"}, model="m", ttl_sec=30)
                cache.get(m, model="m")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


# ---------------------------------------------------------------------------
# 4. Station 2c: TokenWasteAuditor Tests
# ---------------------------------------------------------------------------

def test_token_waste_auditor_counts_and_savings() -> None:
    auditor = TokenWasteAuditor(settings=get_settings())
    bloated_json = json.dumps(
        [
            {"order_id": f"ORD-{i}", "net_revenue": 100.5 + i, "notes": None, "extra": ""}
            for i in range(6)
        ],
        indent=4,
    )
    msgs = [
        {"role": "system", "content": "Current Time: 2026-12-31T12:00:00Z\n   You   are   SQL   agent."},
        {"role": "tool", "content": bloated_json},
    ]
    report = auditor.audit(msgs, prefix_aligned=False)
    assert report.total_tokens > 40
    assert report.json_key_repetition_tokens > 0
    assert report.dynamic_prefix_busting_tokens > 0

    savings = auditor.calculate_savings(
        raw_input_tokens=1500,
        optimized_input_tokens=750,
        estimated_output_tokens=300,
        baseline_model="gpt-4o",
        routed_model="gemini-2.5-flash-lite",
        prefix_cache_hit=True,
        static_prefix_ratio=0.6,
        output_policy="balanced",
    )
    assert savings.input_tokens_saved == 750
    assert savings.input_compression_pct == 50.0
    assert savings.cost_saved_pct > 90.0


# ---------------------------------------------------------------------------
# 5. Station 3: ProtectedTokenGuard, SmartCrusher, ToolPruner, Policy, MLCompressor
# ---------------------------------------------------------------------------

def test_protected_token_guard_bilingual_legal_and_sql() -> None:
    guard = ProtectedTokenGuard()
    text = (
        "Theo Điều 117 Khoản 1 Bộ luật Dân sự 2015 (91/2015/QH13), giao dịch dân sự "
        "KHÔNG được vi phạm điều cấm với mức phạt 15% hoặc 50,000,000 VND. "
        "SQL: SELECT ROUND(SUM(net_revenue) / NULLIF(SUM(delivered_orders), 0), 2) "
        "FROM gold_daily_sales WHERE order_status != 'canceled' AND total_orders >= 10."
    )
    cats = guard.extract_categorized(text)
    assert "Điều 117" in cats["legal_citations"]
    assert "Khoản 1" in cats["legal_citations"]
    assert any("Bộ luật Dân sự 2015" in x for x in cats["legal_citations"])
    assert "gold_daily_sales" in cats["sql_identifiers"]
    assert "net_revenue" in cats["sql_identifiers"]
    assert "NULLIF" in cats["sql_operators"]
    assert "!=" in cats["sql_operators"]
    assert ">=" in cats["sql_operators"]
    assert any("15%" in x for x in cats["numbers_currencies"])
    assert any("không" in x.lower() for x in cats["negations"])

    ok, missing = guard.verify_preserved(text, text)
    assert ok is True
    assert missing == []

    # Removing Điều 117 must be detected
    broken = text.replace("Điều 117", "")
    ok2, missing2 = guard.verify_preserved(text, broken)
    assert ok2 is False
    assert "Điều 117" in missing2


def test_smart_crusher_tabular_compaction_and_zero_false_preservation() -> None:
    crusher = SmartCrusher()
    payload = [
        {"table_name": "gold_daily_sales", "rows": 0, "is_deprecated": False, "notes": None, "tags": []},
        {"table_name": "gold_category_performance", "rows": 72, "is_deprecated": False, "notes": "", "tags": {}},
        {"table_name": "gold_seller_metrics", "rows": 3095, "is_deprecated": False, "notes": None, "tags": []},
        {"table_name": "detail_orders", "rows": 99441, "is_deprecated": False, "notes": None, "tags": []},
    ]
    raw_json = json.dumps(payload, indent=2)
    crushed, stats = crusher.crush_text(raw_json)
    parsed = json.loads(crushed)

    assert "_schema" in parsed and "_rows" in parsed
    assert len(parsed["_rows"]) == 4
    assert "notes" not in parsed["_schema"]
    assert "tags" not in parsed["_schema"]
    # 0 and False MUST NOT be stripped!
    assert parsed["_rows"][0] == ["gold_daily_sales", 0, False]
    assert stats["tabular_arrays_compacted"] == 1
    assert stats["null_fields_stripped"] >= 8
    assert len(crushed) < len(raw_json) * 0.65


def test_dynamic_tool_pruner_bm25_and_explicit_name_preservation() -> None:
    pruner = DynamicToolPruner(threshold=5, top_k=5)
    tools = [
        {"type": "function", "function": {"name": "query_gold_daily_sales", "description": "Query net_revenue and sales"}},
        {"type": "function", "function": {"name": "query_gold_category_performance", "description": "Top product categories"}},
        {"type": "function", "function": {"name": "query_detail_orders", "description": "Detailed customer orders"}},
        {"type": "function", "function": {"name": "lookup_metric_registry", "description": "KPI SQL formulas"}},
        {"type": "function", "function": {"name": "render_chart", "description": "Create Plotly bar/line chart"}},
        {"type": "function", "function": {"name": "send_slack_alert", "description": "Send message to Slack channel"}},
        {"type": "function", "function": {"name": "manage_billing_invoice", "description": "Billing account invoices"}},
        {"type": "function", "function": {"name": "archive_pdf_blob", "description": "Cold archive PDF storage"}},
    ]
    msgs = [
        {
            "role": "user",
            "content": "Tính net_revenue từ gold_daily_sales và dùng archive_pdf_blob để lưu.",
        }
    ]
    kept, info = pruner.prune(tools, msgs)
    assert info["pruned"] is True
    assert kept is not None and len(kept) == 5
    kept_names = info["kept_tools"]
    assert "query_gold_daily_sales" in kept_names
    assert "archive_pdf_blob" in kept_names  # explicitly named tool MUST be kept!

    # <= 5 tools should NOT prune
    small_kept, small_info = pruner.prune(tools[:4], msgs)
    assert small_info["pruned"] is False
    assert small_kept is not None and len(small_kept) == 4


def test_adaptive_output_policy_modes() -> None:
    pol = AdaptiveOutputPolicy()
    base = [{"role": "system", "content": "You are NeuroGate."}, {"role": "user", "content": "Hi"}]

    off_msgs, applied_off = pol.apply(base, policy="off")
    assert applied_off is False
    assert off_msgs == base

    for mode in ("lite", "balanced", "strict"):
        out_msgs, applied = pol.apply(base, policy=mode)
        assert applied is True
        assert f"[Output Policy: {mode}]" in out_msgs[0]["content"]
        # Idempotent: calling again does not duplicate
        out_msgs2, applied2 = pol.apply(out_msgs, policy=mode)
        assert applied2 is False
        assert out_msgs2[0]["content"].count("[Output Policy:") == 1


def test_ml_compressor_activates_only_over_500_tokens_and_preserves_protected() -> None:
    auditor = TokenWasteAuditor()
    comp = MLPromptCompressor(min_tokens=500, auditor=auditor)

    short_msgs = [{"role": "user", "content": "Short question about Điều 117 Bộ luật Dân sự 2015."}]
    out_short, info_short = comp.compress_messages(short_msgs, current_tokens=50, mode="balanced")
    assert info_short["activated"] is False
    assert out_short == short_msgs

    # Build a >500-token message with duplicate boilerplate + protected legal/SQL sentences
    filler_sentences = [
        "Please note that this document is provided for informational purposes only.",
        "Feel free to ask any general questions about the workspace navigation layout.",
        "General background commentary describing standard office workflow procedures without citations.",
    ] * 25
    critical_sentence = (
        "Theo Điều 418 Bộ luật Dân sự 2015, mức phạt vi phạm KHÔNG bị giới hạn 8% như Luật Thương mại 2005; "
        "xem thêm bảng gold_daily_sales với công thức NULLIF(SUM(delivered_orders), 0)."
    )
    long_body = "\n".join(filler_sentences + [critical_sentence])
    long_msgs = [{"role": "user", "content": long_body}]
    toks = auditor.count_messages_tokens(long_msgs)
    assert toks > 500

    out_long, info_long = comp.compress_messages(long_msgs, current_tokens=toks, mode="strict")
    assert info_long["activated"] is True
    assert info_long["sentences_dropped"] > 0
    new_text = out_long[0]["content"]
    assert auditor.count_tokens(new_text) < auditor.count_tokens(long_body)
    assert "Điều 418" in new_text
    assert "Bộ luật Dân sự 2015" in new_text
    assert "KHÔNG" in new_text
    assert "8%" in new_text
    assert "gold_daily_sales" in new_text
    assert "NULLIF" in new_text


def test_context_optimizer_end_to_end_and_mcp_compress_text() -> None:
    opt = ContextOptimizer()
    rag_payload = json.dumps(
        [
            {"article": "Điều 117", "law": "Bộ luật Dân sự 2015", "rule": "không vi phạm điều cấm", "note": None, "extra": ""},
            {"article": "Điều 124", "law": "Bộ luật Dân sự 2015", "rule": "giao dịch giả tạo vô hiệu", "note": None, "extra": ""},
            {"article": "Điều 129", "law": "Bộ luật Dân sự 2015", "rule": "thanh toán 2/3 nghĩa vụ", "note": None, "extra": ""},
            {"article": "Điều 328", "law": "Bộ luật Dân sự 2015", "rule": "đặt cọc gấp đôi 100%", "note": None, "extra": ""},
        ],
        ensure_ascii=False,
        indent=2,
    )
    msgs = [
        {"role": "system", "content": "Current Time: 2026-12-31T08:00:00Z\nSession ID: s-1\nLegal assistant."},
        {"role": "tool", "content": rag_payload},
        {"role": "user", "content": "Hợp đồng giả tạo theo Điều 124 có vô hiệu không?"},
    ]
    res = opt.optimize(msgs, output_policy="balanced")
    assert res.protected_preserved is True
    assert res.prefix_aligned is True
    assert res.tokens_saved > 0
    assert res.latency_ms < 5.0
    combined = "\n".join(str(m.get("content", "")) for m in res.messages)
    assert "Điều 117" in combined and "Điều 124" in combined and "vô hiệu" in combined

    # MCP helper compress_text
    mcp_res = opt.compress_text(rag_payload, mode="balanced", protected_terms=["Điều 124"])
    assert mcp_res["protected_preserved"] is True
    assert mcp_res["tokens_saved"] > 0
    assert "_schema" in mcp_res["optimized_text"]


def test_ponytail_7rung_coding_ladder_auto_activation() -> None:
    pol = AdaptiveOutputPolicy()
    coding_msgs = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Refactor `def parse_orders(rows):` in src/orders.py to fix a KeyError bug."},
    ]
    assert pol.is_coding_task(coding_msgs) is True
    out_code, applied = pol.apply(coding_msgs, policy="balanced")
    assert applied is True
    sys_code = out_code[0]["content"]
    assert "[Output Policy: balanced | Ponytail 7-Rung]" in sys_code
    assert "7-rung ladder" in sys_code
    out_strict, _ = pol.apply(coding_msgs, policy="strict")
    assert "YAGNI" in out_strict[0]["content"]

    legal_msgs = [
        {"role": "system", "content": "You are a legal assistant."},
        {"role": "user", "content": "Giải thích hiệu lực hợp đồng theo Điều 117 Bộ luật Dân sự 2015."},
    ]
    assert pol.is_coding_task(legal_msgs) is False
    out_legal, applied_legal = pol.apply(legal_msgs, policy="balanced")
    assert applied_legal is True
    assert "Ponytail 7-Rung" not in out_legal[0]["content"]
    assert "[Output Policy: balanced]" in out_legal[0]["content"]


def test_cli_log_crusher_strips_ansi_collapses_passed_keeps_failures() -> None:
    crusher = CLILogCrusher()
    passed_lines = [f"\x1b[32mtests/test_suite.py::test_case_{i:02d} PASSED\x1b[0m" for i in range(40)]
    raw_log = "\n".join(
        [
            "============================= test session starts =============================",
            *passed_lines,
            "\x1b[31mtests/test_suite.py::test_critical_bug FAILED\x1b[0m",
            "Traceback (most recent call last):",
            '  File "src/app.py", line 42, in run',
            "AssertionError: expected status 200 got 500",
            "1 failed, 40 passed in 2.14s",
        ]
    )
    crushed, stats = crusher.crush_text(raw_log)
    assert stats["activated"] is True
    assert stats["ansi_stripped"] > 0
    assert stats["lines_collapsed"] >= 30
    assert "\x1b[" not in crushed
    assert len(crushed) < len(raw_log) * 0.5
    # Critical failure lines MUST survive 100% intact
    assert "test_critical_bug FAILED" in crushed
    assert "Traceback (most recent call last):" in crushed
    assert "AssertionError: expected status 200 got 500" in crushed
    assert "1 failed, 40 passed" in crushed
