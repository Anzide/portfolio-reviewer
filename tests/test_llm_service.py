from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import pytest
from pydantic import Field

from portfolio_reviewer.config import AgentLLMConfig, Config, LLMBackendConfig
from portfolio_reviewer.llm import BACKEND_FACTORIES, make_backends
from portfolio_reviewer.llm import service as service_module
from portfolio_reviewer.llm.base import (
    BackendFailed,
    BackendMisconfigured,
    BackendNotAuthenticated,
    BackendNotInstalled,
    BackendQuotaExceeded,
    BackendRefused,
    BackendStatus,
    BackendTimeout,
    Capabilities,
    InvalidOutput,
    LLMBackend,
    LLMRequest,
    LLMResult,
    Usage,
    Vendor,
)
from portfolio_reviewer.llm.service import (
    SLOW_STATUS_S,
    STATUS_RECHECK_S,
    STATUS_TTL_S,
    UNAVAILABLE_TTL_S,
    AllBackendsFailed,
    LLMService,
    NoBackendAvailable,
)
from portfolio_reviewer.models import Model
from portfolio_reviewer.store.db import Store

SECRET_PROMPT = "Position NVDA 1234 shares at cost 98.76 (private prompt text)"


class Verdict(Model):
    ticker: str
    score: float = Field(ge=0, le=1)
    note: str | None = None


GOOD = {"ticker": "NVDA", "score": 0.4, "note": None}
OUT_OF_RANGE = {"ticker": "NVDA", "score": 1.7, "note": None}  # passes the vendor schema only


class FakeBackend:
    def __init__(
        self,
        name: str,
        vendor: Vendor,
        script: list[dict[str, Any] | Exception] | None = None,
        *,
        status: BackendStatus | None = None,
        web: bool = True,
        delay: float = 0.0,
    ):
        self.name = name
        self.vendor = vendor
        self.capabilities = Capabilities(
            schema_enforcement="requested",
            web_search=web,
            reports_tokens=True,
            reports_cost="estimate",
            model_selection=True,
        )
        self.script = list(script or [])
        self._status = status or BackendStatus(True, True, "1.0", "ok")
        self.requests: list[LLMRequest] = []
        self.status_calls = 0
        self.delay = delay
        self.active = 0
        self.max_active = 0

    async def status(self) -> BackendStatus:
        self.status_calls += 1
        return self._status

    async def run(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            item = self.script.pop(0) if self.script else dict(GOOD)
            if isinstance(item, Exception):
                raise item
            return LLMResult(
                data=item,
                raw_text=json.dumps(item),
                backend=self.name,
                vendor=self.vendor,
                model=f"{self.name}-model",
                usage=Usage(
                    input_tokens=100, output_tokens=20, cost_usd=0.002, cost_basis="estimate"
                ),
                duration_s=0.01,
            )
        finally:
            self.active -= 1


def config(chain: list[str], lang: str = "en", **llm: Any) -> Config:
    cfg = Config()
    cfg.general.language = lang  # type: ignore[assignment]
    cfg.llm.chain = chain  # type: ignore[assignment]
    for key, value in llm.items():
        setattr(cfg.llm, key, value)
    return cfg


def service(chain, backends, store=None, **kw) -> LLMService:
    return LLMService(
        config(chain, **kw.pop("cfg", {})), store, {b.name: b for b in backends}, **kw
    )


def ask(svc: LLMService, **kw: Any):
    return asyncio.run(
        svc.run_structured("risk", "You are a risk analyst.", SECRET_PROMPT, Verdict, **kw)
    )


# -- happy path and logging -----------------------------------------------------------


def test_first_backend_answers_and_attempt_is_logged():
    store = Store(":memory:")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex], store)
    instance, result = ask(svc, run_id="run1")
    assert instance == Verdict(ticker="NVDA", score=0.4)
    assert (result.backend, result.attempts, result.warnings) == ("claude_code", 1, [])
    assert codex.requests == []
    req = claude.requests[0]
    assert req.agent == "risk" and req.user_prompt == SECRET_PROMPT
    assert req.json_schema["additionalProperties"] is False
    assert req.timeout_s == 300.0 and req.allow_web_search is False
    records = store.llm_calls(run_id="run1")
    assert len(records) == 1
    rec = records[0]
    assert (rec.agent, rec.backend, rec.model, rec.ok, rec.attempts) == (
        "risk",
        "claude_code",
        "claude_code-model",
        True,
        1,
    )
    # The fake reports a list-price estimate: it is stored, marked as an estimate.
    assert (rec.input_tokens, rec.output_tokens, rec.cost_usd, rec.error) == (100, 20, 0.002, None)
    assert rec.cost_basis == "estimate"
    # Metadata only: no prompt text anywhere in the stored record.
    assert "NVDA 1234" not in rec.model_dump_json()


def test_invalid_output_gets_one_repair_attempt():
    store = Store(":memory:")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [OUT_OF_RANGE, GOOD])
    svc = service(["claude_code"], [claude], store)
    instance, result = ask(svc, run_id="r")
    assert instance.score == 0.4 and result.attempts == 2
    assert result.warnings == []  # a repaired answer is not a fail-over
    repair = claude.requests[1].user_prompt
    assert repair.startswith(SECRET_PROMPT)
    assert "Your previous answer failed validation:" in repair
    assert "- $.score: Input should be less than or equal to 1" in repair
    assert repair.endswith("Return only an object matching the schema.")
    records = sorted(store.llm_calls(run_id="r"), key=lambda r: r.attempts)
    assert [(r.ok, r.attempts) for r in records] == [(False, 1), (True, 2)]
    assert records[0].error == "InvalidOutput: 1 validation error(s) at $.score"


def test_second_invalid_output_fails_over():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [{"x": 1}, OUT_OF_RANGE])
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex])
    _, result = ask(svc)
    assert result.backend == "codex" and result.attempts == 3
    assert len(claude.requests) == 2 and len(codex.requests) == 1
    assert result.warnings == [
        "Answered by codex after other backends failed: claude_code: "
        "InvalidOutput: 1 validation error(s) at $.score."
    ]
    # A fresh, un-repaired prompt for the next backend.
    assert codex.requests[0].user_prompt == SECRET_PROMPT


@pytest.mark.parametrize(
    "error",
    [BackendTimeout("slow"), BackendQuotaExceeded("limit"), BackendFailed("exit 1")],
)
def test_transient_errors_fail_over_without_retry(error):
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [error])
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex])
    _, result = ask(svc)
    assert result.backend == "codex" and len(claude.requests) == 1


def test_misconfiguration_is_raised_at_once():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendMisconfigured("unknown model")])
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex])
    with pytest.raises(BackendMisconfigured, match="unknown model"):
        ask(svc)
    assert codex.requests == []


def test_not_signed_in_marks_backend_unavailable_for_a_while():
    now = [1000.0]
    claude = FakeBackend(
        "claude_code", Vendor.ANTHROPIC, [BackendNotAuthenticated("no_credential")]
    )
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex], clock=lambda: now[0])
    ask(svc)
    ask(svc)
    assert len(claude.requests) == 1 and len(codex.requests) == 2
    assert svc.unavailable() == {
        "claude_code": "not signed in. Run 'claude' in a terminal and sign in with /login."
    }
    asyncio.run(svc.status_all(refresh=True))
    assert svc.unavailable() == {}

    # Without a refresh the mark lapses on its own: the user may have signed in.
    claude.script = [BackendNotAuthenticated("no_credential")]
    ask(svc)
    assert "claude_code" in svc.unavailable()
    now[0] += UNAVAILABLE_TTL_S - 1
    ask(svc)
    assert len(claude.requests) == 2
    now[0] += 2
    assert svc.unavailable() == {}
    _, result = ask(svc)
    assert result.backend == "claude_code" and len(claude.requests) == 3


def test_quota_rests_the_backend_until_cooldown_passes():
    now = [1000.0]
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendQuotaExceeded("429")])
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(
        ["claude_code", "codex"], [claude, codex], quota_cooldown_s=600, clock=lambda: now[0]
    )
    ask(svc)
    now[0] += 300
    ask(svc)
    assert len(claude.requests) == 1
    now[0] += 301
    _, result = ask(svc)
    assert result.backend == "claude_code" and len(claude.requests) == 2


def test_refusal_skips_the_same_vendor():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendRefused("declined")])
    api = FakeBackend("anthropic_api", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "anthropic_api", "codex"], [claude, api, codex])
    _, result = ask(svc)
    assert result.backend == "codex" and api.requests == []
    assert (
        "anthropic_api: skipped: another backend from the same vendor declined"
        in (result.warnings[0])
    )


def test_attempt_budget_is_four_per_request():
    bad = [{"x": 1}, {"x": 1}]
    a = FakeBackend("claude_code", Vendor.ANTHROPIC, list(bad))
    b = FakeBackend("codex", Vendor.OPENAI, list(bad))
    c = FakeBackend("agy", Vendor.GOOGLE)
    svc = service(["claude_code", "codex", "agy"], [a, b, c])
    with pytest.raises(AllBackendsFailed) as info:
        ask(svc)
    assert (len(a.requests), len(b.requests), c.requests) == (2, 2, [])
    assert info.value.errors["agy"] == "skipped: the attempt limit for one request was reached"
    assert str(info.value).startswith("Every LLM backend failed for the 'risk' agent.")


def test_backend_cut_off_by_the_budget_still_reports_its_error():
    # claude_code: 2 attempts, codex: 1 (quota), agy: 1 invalid answer = 4.
    # agy's repair attempt is over budget; its error must still be reported.
    a = FakeBackend("claude_code", Vendor.ANTHROPIC, [{"x": 1}, {"x": 1}])
    b = FakeBackend("codex", Vendor.OPENAI, [BackendQuotaExceeded("limit")])
    c = FakeBackend("agy", Vendor.GOOGLE, [OUT_OF_RANGE])
    svc = service(["claude_code", "codex", "agy"], [a, b, c])
    with pytest.raises(AllBackendsFailed) as info:
        ask(svc)
    assert (len(a.requests), len(b.requests), len(c.requests)) == (2, 1, 1)
    assert info.value.errors["agy"] == "InvalidOutput: 1 validation error(s) at $.score"
    assert "- agy: InvalidOutput" in str(info.value)


def test_backend_marked_unusable_by_a_concurrent_request_is_reported():
    slow = FakeBackend(
        "claude_code",
        Vendor.ANTHROPIC,
        [BackendFailed("exit 1"), BackendFailed("exit 1")],
        delay=0.05,
    )
    codex = FakeBackend("codex", Vendor.OPENAI, [BackendNotAuthenticated("401")])
    svc = service(["claude_code", "codex"], [slow, codex])

    async def both():
        first = svc.run_structured("risk", "s", "u", Verdict)
        # The critic-style request tries codex first and finds it signed out
        # while the first request is still waiting for claude_code.
        second = svc.run_structured("critic", "s", "u", Verdict, avoid_vendor=Vendor.ANTHROPIC)
        return await asyncio.gather(first, second, return_exceptions=True)

    first, second = asyncio.run(both())
    assert isinstance(first, AllBackendsFailed)
    assert first.errors["codex"] == "not signed in. Run 'codex login' in a terminal."
    assert len(codex.requests) == 1  # the first request did not call it again


def test_unexpected_backend_bug_propagates_and_is_logged():
    store = Store(":memory:")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [ZeroDivisionError("bug")])
    svc = service(["claude_code"], [claude], store)
    with pytest.raises(ZeroDivisionError):
        ask(svc, run_id="bug")
    [rec] = store.llm_calls(run_id="bug")
    assert rec.ok is False and rec.error == "ZeroDivisionError: bug"


# -- availability ----------------------------------------------------------------------


def test_no_usable_backend_says_what_to_install_or_sign_in_to():
    claude = FakeBackend(
        "claude_code", Vendor.ANTHROPIC, status=BackendStatus(False, None, None, "not found")
    )
    api = FakeBackend("anthropic_api", Vendor.ANTHROPIC, status=BackendStatus(True, False))
    svc = service(["claude_code", "codex", "anthropic_api"], [claude, api])
    with pytest.raises(NoBackendAvailable) as info:
        ask(svc)
    reasons = info.value.reasons
    assert reasons["claude_code"].startswith("not installed. Install Claude Code")
    assert reasons["codex"] == "not available in this version of the app"
    assert reasons["anthropic_api"].startswith("not signed in. Run 'ant auth login'")
    assert info.value.failover is False
    assert claude.requests == [] and api.requests == []


def test_no_backend_message_in_chinese():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, status=BackendStatus(True, False))
    svc = service(["claude_code"], [claude], cfg={"lang": "zh"})
    with pytest.raises(NoBackendAvailable) as info:
        ask(svc)
    assert str(info.value).startswith("没有可用于“risk” agent 的模型后端。")
    assert "未登录。请在终端运行 claude" in info.value.reasons["claude_code"]


@pytest.mark.parametrize(
    ("lang", "expected"),
    [
        ("en", "No LLM backend is available for the 'holding risk' agent."),
        ("zh", "没有可用于“个股风险” agent 的模型后端。"),
    ],
)
def test_no_backend_message_names_the_agent_role_not_its_id(lang, expected):
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, status=BackendStatus(True, False))
    svc = service(["claude_code"], [claude], cfg={"lang": lang})
    with pytest.raises(NoBackendAvailable) as info:
        asyncio.run(svc.run_structured("holding_risk", "s", "u", Verdict))
    assert str(info.value).startswith(expected)
    assert "holding_risk" not in str(info.value)


def test_all_disabled_chain():
    cfg = config(["claude_code"])
    cfg.llm.backends["claude_code"] = LLMBackendConfig(enabled=False)
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    svc = LLMService(cfg, None, {"claude_code": claude})
    with pytest.raises(NoBackendAvailable, match="turned off in settings"):
        ask(svc)


def test_backend_hint_attribute_wins():
    claude = FakeBackend("custom", Vendor.GOOGLE, status=BackendStatus(False, None))
    claude.setup_hints = {  # type: ignore[attr-defined]
        "install": {"en": "Get it from example.org.", "zh": "从 example.org 获取。"},
        "login": {"en": "x", "zh": "x"},
    }
    svc = service(["custom"], [claude])
    with pytest.raises(NoBackendAvailable) as info:
        ask(svc)
    assert info.value.reasons["custom"] == "not installed. Get it from example.org."


def test_usable_status_is_cached_until_it_expires():
    now = [1000.0]
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    svc = service(["claude_code"], [claude], clock=lambda: now[0])
    ask(svc)
    ask(svc)
    statuses = asyncio.run(svc.status_all())
    assert statuses["claude_code"].authenticated is True
    assert claude.status_calls == 1
    asyncio.run(svc.status_all(refresh=True))
    assert claude.status_calls == 2
    now[0] += STATUS_TTL_S - 1
    asyncio.run(svc.status_all())
    assert claude.status_calls == 2
    now[0] += 2
    asyncio.run(svc.status_all())
    assert claude.status_calls == 3


def test_signing_in_is_noticed_without_a_restart():
    # The setup page says: sign in, then reload. The reload must see it.
    now = [1000.0]
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, status=BackendStatus(True, False))
    svc = service(["claude_code"], [claude], clock=lambda: now[0])
    assert asyncio.run(svc.status_all())["claude_code"].usable is False
    with pytest.raises(NoBackendAvailable):
        ask(svc)
    assert claude.status_calls == 1  # the same page load does not check twice
    claude._status = BackendStatus(True, True, "1.0", "ok")
    now[0] += STATUS_RECHECK_S + 0.1
    assert asyncio.run(svc.status_all())["claude_code"].usable is True
    _, result = ask(svc)
    assert result.backend == "claude_code" and claude.status_calls == 2


def test_slow_status_check_is_refreshed_in_the_background():
    now = [1000.0]
    release = threading.Event()

    class Slow(FakeBackend):
        async def status(self) -> BackendStatus:
            self.status_calls += 1
            if self.status_calls > 1:
                # A later check waits until the test has its answer: proof that
                # the caller did not wait for this one.
                await asyncio.to_thread(release.wait, 5)
            now[0] += SLOW_STATUS_S + 1  # the check took a while
            return BackendStatus(True, True, str(self.status_calls), "ok")

    slow = Slow("claude_code", Vendor.ANTHROPIC)
    svc = service(["claude_code"], [slow], clock=lambda: now[0])
    assert asyncio.run(svc.status_all())["claude_code"].version == "1"  # first check waits
    now[0] += STATUS_TTL_S + 1
    assert asyncio.run(svc.status_all())["claude_code"].version == "1"  # stale, at once
    assert asyncio.run(svc.status_all())["claude_code"].version == "1"
    release.set()
    for thread in list(svc._status_threads):
        thread.join(5)
    assert slow.status_calls == 2  # one background check, not one per look
    assert asyncio.run(svc.status_all())["claude_code"].version == "2"


def test_status_errors_do_not_crash_status_all():
    class Broken(FakeBackend):
        async def status(self) -> BackendStatus:
            raise BackendFailed("cannot run --version")

    svc = service(["claude_code"], [Broken("claude_code", Vendor.ANTHROPIC)])
    status = asyncio.run(svc.status_all())["claude_code"]
    assert status.authenticated is None
    assert status.detail == "The status check failed (BackendFailed: cannot run --version)."
    svc_zh = service(["claude_code"], [Broken("claude_code", Vendor.ANTHROPIC)], cfg={"lang": "zh"})
    detail_zh = asyncio.run(svc_zh.status_all())["claude_code"].detail
    assert detail_zh == "状态检查失败（BackendFailed: cannot run --version）。"


# -- vendor preference, web search, overrides ------------------------------------------


def test_avoid_vendor_prefers_another_vendor():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = service(["claude_code", "codex"], [claude, codex])
    _, result = ask(svc, avoid_vendor=Vendor.ANTHROPIC)
    assert result.vendor is Vendor.OPENAI and result.warnings == []
    assert claude.requests == []


def test_avoid_vendor_reports_when_it_could_not():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI, status=BackendStatus(True, False))
    svc = service(["claude_code", "codex"], [claude, codex])
    _, result = ask(svc, avoid_vendor="anthropic")
    assert result.vendor is Vendor.ANTHROPIC
    assert result.warnings == [
        "No backend from a vendor other than anthropic was available, so claude_code "
        "(also anthropic) was used."
    ]


def test_web_search_needs_the_global_switch():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    svc = service(["claude_code"], [claude])
    _, result = ask(svc, allow_web_search=True)
    assert claude.requests[0].allow_web_search is False
    assert result.warnings == [
        "Web search is turned off in settings, so this agent ran without it."
    ]

    claude2 = FakeBackend("claude_code", Vendor.ANTHROPIC)
    svc2 = service(["claude_code"], [claude2], cfg={"allow_web_search": True})
    _, result2 = ask(svc2, allow_web_search=True)
    assert claude2.requests[0].allow_web_search is True and result2.warnings == []
    ask(svc2)
    assert claude2.requests[1].allow_web_search is False  # not requested: stays off


def test_backend_without_web_search_runs_without_it():
    agy = FakeBackend("agy", Vendor.GOOGLE, web=False)
    svc = service(["agy"], [agy], cfg={"allow_web_search": True})
    _, result = ask(svc, allow_web_search=True)
    assert agy.requests[0].allow_web_search is False
    assert result.warnings == ["agy cannot search the web, so this answer used no web search."]


def test_agent_overrides_chain_model_and_effort():
    cfg = config(["claude_code", "codex"])
    cfg.llm.agents["risk"] = AgentLLMConfig(chain=["codex"], model="gpt-x", effort="high")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI)
    svc = LLMService(cfg, None, {"claude_code": claude, "codex": codex})
    ask(svc)
    assert claude.requests == []
    assert (codex.requests[0].model, codex.requests[0].effort) == ("gpt-x", "high")


def test_agent_model_goes_to_the_first_backend_only_and_fail_over_still_works():
    # model = "opus" is a Claude alias: sending it to Codex made Codex raise
    # BackendMisconfigured, which stopped the fail-over before agy.
    cfg = config(["claude_code", "codex", "agy"])
    cfg.llm.agents["risk"] = AgentLLMConfig(model="opus", effort="high")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendTimeout("slow")])
    claude.efforts = ("low", "medium", "high")  # type: ignore[attr-defined]

    class Picky(FakeBackend):
        async def run(self, request: LLMRequest) -> LLMResult:
            if request.model not in (None, f"{self.name}-own"):
                self.requests.append(request)
                raise BackendMisconfigured(f"{self.name}: unknown model {request.model}")
            if request.effort not in (None, *self.efforts):
                self.requests.append(request)
                raise BackendMisconfigured(f"{self.name}: bad effort {request.effort}")
            return await super().run(request)

    codex = Picky("codex", Vendor.OPENAI, [BackendFailed("exit 1")])
    codex.efforts = ("low", "medium", "high")  # type: ignore[attr-defined]
    agy = Picky("agy", Vendor.GOOGLE)
    agy.efforts = ("none", "low")  # type: ignore[attr-defined]
    svc = LLMService(cfg, None, {"claude_code": claude, "codex": codex, "agy": agy})
    _, result = ask(svc)
    assert result.backend == "agy"
    assert (claude.requests[0].model, claude.requests[0].effort) == ("opus", "high")
    # Later backends use their own model; the effort only where it is valid.
    assert (codex.requests[0].model, codex.requests[0].effort) == (None, "high")
    assert (agy.requests[0].model, agy.requests[0].effort) == (None, None)


def test_agent_effort_is_not_sent_to_a_backend_that_does_not_list_its_efforts():
    cfg = config(["claude_code", "codex"])
    cfg.llm.agents["risk"] = AgentLLMConfig(effort="high")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendFailed("exit 1")])
    codex = FakeBackend("codex", Vendor.OPENAI)  # no ``efforts`` attribute
    svc = LLMService(cfg, None, {"claude_code": claude, "codex": codex})
    ask(svc)
    assert claude.requests[0].effort == "high" and codex.requests[0].effort is None


def test_agent_model_is_not_passed_on_when_the_first_backend_is_skipped():
    # "The first backend" is fixed by the settings: when it is not signed in,
    # the next one is tried with its own model, never with the agent's.
    cfg = config(["claude_code", "codex"])
    cfg.llm.agents["risk"] = AgentLLMConfig(model="opus", effort="high")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, status=BackendStatus(True, False))
    codex = FakeBackend("codex", Vendor.OPENAI)
    codex.efforts = ("low", "medium", "high")  # type: ignore[attr-defined]
    svc = LLMService(cfg, None, {"claude_code": claude, "codex": codex})
    _, result = ask(svc)
    assert result.backend == "codex" and claude.requests == []
    assert (codex.requests[0].model, codex.requests[0].effort) == (None, "high")


def test_avoid_vendor_does_not_change_which_backend_gets_the_agent_model():
    cfg = config(["claude_code", "codex"])
    cfg.llm.agents["risk"] = AgentLLMConfig(model="opus")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC)
    codex = FakeBackend("codex", Vendor.OPENAI, [BackendFailed("exit 1")])
    svc = LLMService(cfg, None, {"claude_code": claude, "codex": codex})
    _, result = ask(svc, avoid_vendor=Vendor.ANTHROPIC)
    # codex runs first after the reorder but is not the chain's first backend.
    assert codex.requests[0].model is None
    assert result.backend == "claude_code" and claude.requests[0].model == "opus"


def test_service_docstring_states_the_override_rule_as_implemented():
    doc = service_module.__doc__ or ""
    rule = doc.split("Per-agent overrides", 1)[1].split("``avoid_vendor`` (used by", 1)[0]
    for phrase in (
        "chain_for(agent)",
        "no backend gets the agent's model",
        "does not change which backend it is",
        "``model`` goes to the first backend only",
        "``efforts`` attribute",
        "raises ``BackendMisconfigured``",
        "An empty ``model`` or ``effort`` means not set",
    ):
        assert phrase in " ".join(rule.split()), phrase


def test_answer_that_fails_validation_is_logged_with_its_cost():
    store = Store(":memory:")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [OUT_OF_RANGE, GOOD])
    ask(service(["claude_code"], [claude], store), run_id="r")
    first, second = sorted(store.llm_calls(run_id="r"), key=lambda r: r.attempts)
    assert (first.ok, first.cost_usd, first.cost_basis) == (False, 0.002, "estimate")
    assert (second.ok, second.cost_usd, second.cost_basis) == (True, 0.002, "estimate")


def test_every_real_backend_lists_its_efforts(tmp_path, monkeypatch):
    from portfolio_reviewer.llm import agy, anthropic_api, claude_code, codex

    monkeypatch.setenv("PFR_HOME", str(tmp_path))
    modules = {
        "agy": agy,
        "anthropic_api": anthropic_api,
        "claude_code": claude_code,
        "codex": codex,
    }
    for name, backend in make_backends(Config()).items():
        assert tuple(backend.efforts) == modules[name].EFFORTS


def test_cost_is_stored_with_its_basis():
    store = Store(":memory:")

    def billed(usage: Usage) -> type[FakeBackend]:
        class Billed(FakeBackend):
            async def run(self, request: LLMRequest) -> LLMResult:
                result = await super().run(request)
                result.usage = usage
                return result

        return Billed

    cases = {
        "paid": (Usage(cost_usd=0.5, cost_basis="actual"), 0.5, "actual"),
        # A subscription's list price is not money spent: kept, marked an estimate.
        "subscription": (Usage(cost_usd=0.002, cost_basis="estimate"), 0.002, "estimate"),
        "no_cost": (Usage(cost_usd=None, cost_basis="none"), None, "none"),
        # A basis without a usable figure stores nothing and claims nothing.
        "missing": (Usage(cost_usd=None, cost_basis="actual"), None, "none"),
        "nan": (Usage(cost_usd=float("nan"), cost_basis="estimate"), None, "none"),
        # A figure the backend did not label is not stored as either kind.
        "unlabelled": (Usage(cost_usd=0.3, cost_basis="none"), None, "none"),
    }
    for run_id, (usage, cost, basis) in cases.items():
        backend = billed(usage)("anthropic_api", Vendor.ANTHROPIC)
        ask(service(["anthropic_api"], [backend], store), run_id=run_id)
        rec = store.llm_calls(run_id=run_id)[0]
        assert (rec.cost_usd, rec.cost_basis) == (cost, basis), run_id


def test_failed_attempt_is_logged_without_a_cost():
    store = Store(":memory:")
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, [BackendFailed("exit 1")])
    svc = service(["claude_code", "codex"], [claude, FakeBackend("codex", Vendor.OPENAI)], store)
    ask(svc, run_id="r")
    failed = next(r for r in store.llm_calls(run_id="r") if not r.ok)
    assert (failed.cost_usd, failed.cost_basis) == (None, "none")


def test_concurrency_is_limited_per_backend():
    claude = FakeBackend("claude_code", Vendor.ANTHROPIC, delay=0.02)
    svc = service(["claude_code"], [claude], cfg={"max_parallel_per_backend": 2})

    async def many():
        await asyncio.gather(*(svc.run_structured("risk", "s", "u", Verdict) for _ in range(6)))

    asyncio.run(many())
    assert len(claude.requests) == 6 and claude.max_active == 2


# -- registry ----------------------------------------------------------------------------


def test_make_backends_registers_every_factory():
    backends = make_backends(Config())
    # Other backends register themselves in the same table; these two must be there.
    assert set(backends) == set(BACKEND_FACTORIES) >= {"claude_code", "anthropic_api"}
    assert all(isinstance(b, LLMBackend) for b in backends.values())
    assert backends["claude_code"].vendor is Vendor.ANTHROPIC


def test_registering_a_backend_is_one_entry(monkeypatch):
    monkeypatch.setitem(
        BACKEND_FACTORIES, "agy", lambda cfg, config: FakeBackend("agy", Vendor.GOOGLE)
    )
    assert make_backends(Config())["agy"].vendor is Vendor.GOOGLE


def test_invalid_output_error_type_is_retryable():
    assert InvalidOutput("x").retry_same and not BackendNotInstalled("x").retry_same
