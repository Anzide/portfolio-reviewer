import httpx
import pytest

from portfolio_reviewer.net import HostPaused, HostPolicy, Http, HttpError, redact


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make(handler, fake: FakeTime, **kwargs) -> Http:
    return Http(
        transport=httpx.MockTransport(handler), sleep=fake.sleep, clock=fake.clock, **kwargs
    )


def test_redact_hides_query_secrets_and_literals():
    url = "https://x.test/SendRequest?t=123456789012&q=42&v=3"
    assert redact(url) == "https://x.test/SendRequest?t=***&q=42&v=3"
    assert redact("key sk-abcdef123 leaked", ("sk-abcdef123",)) == "key *** leaked"
    assert "TOKEN9" not in redact("https://x.test/a?apikey=TOKEN9&b=1&api_key=TOKEN9")


def test_user_agent_and_policy_lookup_by_parent_domain():
    seen = []

    def handler(request):
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, json={"ok": True})

    http = make(
        handler,
        FakeTime(),
        user_agent="default-agent",
        policies={"sec.gov": HostPolicy(user_agent="pfr me@example.com")},
    )
    assert http.get_json("https://data.sec.gov/submissions/CIK1.json") == {"ok": True}
    http.get("https://example.org/")
    http.get("https://example.org/", headers={"User-Agent": "custom"})
    assert seen == ["pfr me@example.com", "default-agent", "custom"]


def test_min_interval_spaces_requests():
    fake = FakeTime()
    http = make(
        lambda r: httpx.Response(200), fake, policies={"x.test": HostPolicy(min_interval_s=1.0)}
    )
    for _ in range(3):
        http.get("https://x.test/")
    assert fake.sleeps == [1.0, 1.0]


def test_per_minute_cap_waits_for_the_window():
    fake = FakeTime()
    http = make(
        lambda r: httpx.Response(200), fake, policies={"x.test": HostPolicy(max_per_minute=2)}
    )
    http.get("https://x.test/")
    fake.now += 10
    http.get("https://x.test/")
    http.get("https://x.test/")  # third within the minute: waits until the first is 60 s old
    assert fake.sleeps == [50.0]


def test_retries_on_429_then_succeeds_and_honours_retry_after():
    fake = FakeTime()
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, text="ok")

    assert make(handler, fake).get_text("https://x.test/") == "ok"
    assert fake.sleeps == [7.0]


def test_client_errors_are_not_retried_and_do_not_trip_the_breaker():
    fake = FakeTime()
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    http = make(handler, fake)
    for _ in range(5):
        with pytest.raises(HttpError) as err:
            http.get("https://x.test/missing?token=SECRETSECRET")
        assert err.value.status == 404 and not err.value.retryable
        assert "SECRETSECRET" not in str(err.value) and "SECRETSECRET" not in err.value.url
    assert len(calls) == 5 and fake.sleeps == []


def test_breaker_pauses_host_after_repeated_failures_then_recovers():
    fake = FakeTime()
    calls = []
    healthy = {"value": False}

    def handler(request):
        calls.append(1)
        if healthy["value"]:
            return httpx.Response(200)
        raise httpx.ConnectError("boom")

    policy = HostPolicy(max_retries=1, breaker_threshold=2, breaker_cooldown_s=600)
    http = make(handler, fake, policies={"x.test": policy})
    for _ in range(2):
        with pytest.raises(HttpError) as err:
            http.get("https://x.test/")
        assert err.value.status is None and err.value.retryable
    assert len(calls) == 4  # two calls, each with one retry
    with pytest.raises(HostPaused):
        http.get("https://x.test/")
    assert len(calls) == 4 and http.is_paused("x.test")
    assert not http.is_paused("other.test")  # other hosts are unaffected
    healthy["value"] = True
    fake.now += 601
    assert http.get("https://x.test/").status_code == 200


def test_ok_statuses_and_bad_json():
    http = make(lambda r: httpx.Response(204), FakeTime())
    assert http.get("https://x.test/", ok_statuses=(200, 204)).status_code == 204
    http = make(lambda r: httpx.Response(200, text="<html>"), FakeTime())
    with pytest.raises(HttpError):
        http.get_json("https://x.test/")


def test_rate_group_shares_budget_and_breaker_across_hosts():
    fake = FakeTime()
    sec = HostPolicy(min_interval_s=0.2, rate_group="sec", max_retries=0, breaker_threshold=1)
    http = make(
        lambda r: httpx.Response(200), fake, policies={"www.sec.gov": sec, "data.sec.gov": sec}
    )
    http.get("https://www.sec.gov/a")
    http.get("https://data.sec.gov/b")
    assert fake.sleeps == [pytest.approx(0.2)]

    def down(request):
        raise httpx.ConnectError("boom")

    http = make(down, FakeTime(), policies={"www.sec.gov": sec, "data.sec.gov": sec})
    with pytest.raises(HttpError):
        http.get("https://www.sec.gov/a")
    assert http.is_paused("data.sec.gov")
    with pytest.raises(HostPaused):
        http.get("https://data.sec.gov/b")


def test_same_site_redirect_keeps_headers_and_cross_site_drops_them():
    seen = []

    def handler(request):
        seen.append(
            (
                request.url.host,
                request.headers.get("user-agent"),
                request.headers.get("authorization"),
                request.method,
            )
        )
        if request.url.host == "cdn.cboe.test":
            return httpx.Response(307, headers={"Location": "https://cdn-api.cboe.test/data.csv"})
        if request.url.host == "www.sec.test":
            return httpx.Response(302, headers={"Location": "https://tracker.other.test/x"})
        return httpx.Response(200, text="ok")

    http = make(
        handler,
        FakeTime(),
        user_agent="generic",
        policies={"sec.test": HostPolicy(user_agent="pfr me@example.com")},
    )
    assert (
        http.get_text("https://cdn.cboe.test/data.csv", headers={"Authorization": "Bearer abcdef"})
        == "ok"
    )
    assert seen[-1] == ("cdn-api.cboe.test", "generic", "Bearer abcdef", "GET")

    seen.clear()
    assert (
        http.get_text(
            "https://www.sec.test/doc",
            headers={"Authorization": "Bearer abcdef"},
            params={"q": "1"},
        )
        == "ok"
    )
    assert seen[0] == ("www.sec.test", "pfr me@example.com", "Bearer abcdef", "GET")
    # The contact address and the credential stay with the site they were meant for.
    assert seen[1] == ("tracker.other.test", "generic", None, "GET")


def test_redirect_loop_and_post_to_get():
    def loop(request):
        return httpx.Response(302, headers={"Location": "/again"})

    with pytest.raises(HttpError) as err:
        make(loop, FakeTime()).get("https://x.test/")
    assert "too many redirects" in str(err.value)

    methods = []

    def handler(request):
        methods.append(request.method)
        if request.url.path == "/submit":
            return httpx.Response(303, headers={"Location": "/done"})
        return httpx.Response(200, json={"ok": True})

    assert make(handler, FakeTime()).post_json("https://x.test/submit", {"a": 1}).json() == {
        "ok": True
    }
    assert methods == ["POST", "GET"]


# -- error texts follow the report language ----------------------------------------


def test_error_texts_are_written_in_the_client_language():
    def handler(request):
        if request.url.path == "/down":
            raise httpx.ConnectError("boom")
        if request.url.path == "/html":
            return httpx.Response(200, text="<html>")
        return httpx.Response(404)

    policy = HostPolicy(max_retries=0, breaker_threshold=1, breaker_cooldown_s=600)
    http = make(handler, FakeTime(), policies={"x.test": policy}, lang="zh")
    with pytest.raises(HttpError) as missing:
        http.get("https://x.test/gone?token=SECRETSECRET")
    assert str(missing.value) == "GET https://x.test/gone?token=*** 返回 HTTP 404"
    with pytest.raises(HttpError) as bad_json:
        http.get_json("https://x.test/html")
    assert str(bad_json.value) == "https://x.test/html 返回的不是 JSON"
    with pytest.raises(HttpError) as down:
        http.get("https://x.test/down")
    assert str(down.value) == "GET https://x.test/down 失败（ConnectError）"
    with pytest.raises(HostPaused) as paused:
        http.get("https://x.test/")
    assert str(paused.value) == "x.test 连续失败，已暂停访问一段时间"
    # English stays as it was.
    en = make(handler, FakeTime(), policies={"x.test": policy})
    with pytest.raises(HttpError) as err:
        en.get("https://x.test/gone")
    assert str(err.value) == "GET https://x.test/gone returned HTTP 404"


def test_redirect_loop_text_in_chinese():
    def handler(request):
        return httpx.Response(302, headers={"Location": "https://x.test/again"})

    http = make(handler, FakeTime(), lang="zh")
    with pytest.raises(HttpError) as err:
        http.get("https://x.test/")
    assert str(err.value) == "GET https://x.test/again 重定向次数过多"
