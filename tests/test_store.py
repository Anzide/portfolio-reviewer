import json
import logging
import os
import sqlite3
import stat
import traceback
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from portfolio_reviewer.config import Config, ConfigError
from portfolio_reviewer.events.models import Event, EventSeverity, EventType
from portfolio_reviewer.findings.models import (
    Comparator,
    Finding,
    FindingKind,
    FindingOutcome,
    FindingStatus,
    Metric,
    OutcomeResult,
    Severity,
    VerificationSpec,
)
from portfolio_reviewer.models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)
from portfolio_reviewer.store.db import RunKind, RunStatus, Store
from portfolio_reviewer.thesis.models import Thesis

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def _snapshot(as_of: date, qty: float = 50) -> PortfolioSnapshot:
    goog = Instrument(symbol="GOOG", asset_class=AssetClass.STOCK)
    return PortfolioSnapshot(
        account_id="U0000000",
        as_of=as_of,
        source="test",
        positions=[
            Position(
                instrument=goog,
                quantity=qty,
                mark_price=250.0,
                market_value=qty * 250.0,
                market_value_base=qty * 250.0,
            )
        ],
        summary=AccountSummary(net_liquidation=qty * 250.0 + 100, cash=100),
    )


def _trade(trade_id: str, d: date) -> Trade:
    return Trade(
        trade_id=trade_id,
        account_id="U0000000",
        instrument=Instrument(symbol="GOOG", asset_class=AssetClass.STOCK),
        trade_datetime=datetime(d.year, d.month, d.day, 15, 0, tzinfo=UTC),
        trade_date=d,
        side=Side.BUY,
        quantity=10,
        price=280.0,
        proceeds=-2800.0,
    )


def test_instrument_keys():
    assert Instrument(symbol="goog", asset_class=AssetClass.STOCK).key == "GOOG"
    put = Instrument(
        symbol="SOXX  270115P00200000",
        asset_class=AssetClass.OPTION,
        underlying_symbol="SOXX",
        expiry=date(2027, 1, 15),
        strike=200.0,
        right=OptionRight.PUT,
        multiplier=100,
    )
    assert put.key == "SOXX 270115P00200000"
    assert put.market_symbol == "SOXX"
    frac = Instrument(
        symbol="X",
        asset_class=AssetClass.OPTION,
        underlying_symbol="X",
        expiry=date(2027, 1, 15),
        strike=12.5,
        right=OptionRight.CALL,
    )
    assert frac.key == "X 270115C00012500"


def test_snapshots_and_trades_merge():
    store = Store(":memory:")
    store.save_statement(
        BrokerStatement(
            snapshot=_snapshot(date(2026, 12, 10)), trades=[_trade("t1", date(2026, 12, 9))]
        )
    )
    store.save_statement(
        BrokerStatement(
            snapshot=_snapshot(date(2026, 12, 11), qty=60),
            trades=[_trade("t1", date(2026, 12, 9)), _trade("t2", date(2026, 12, 11))],
        )
    )
    assert store.snapshot_dates() == [date(2026, 12, 10), date(2026, 12, 11)]
    assert store.latest_snapshot().positions[0].quantity == 60
    assert store.snapshot_on(date(2026, 12, 10)).positions[0].quantity == 50
    assert store.snapshot_on(date(2026, 12, 1)) is None
    assert [t.trade_id for t in store.trades()] == ["t1", "t2"]
    assert [t.trade_id for t in store.trades(since=date(2026, 12, 10))] == ["t2"]
    assert len(store.trades(market_symbol="goog")) == 2
    assert store.account_ids() == ["U0000000"]


def test_prices_roundtrip_and_coverage():
    store = Store(":memory:")
    assert store.price_coverage("GOOG") is None
    assert store.prices("GOOG").empty
    frame = pd.DataFrame(
        {
            "close": [100.0, 101.0, float("nan")],
            "adj_close": [99.0, 100.0, 1.0],
            "volume": [1e6, None, 5.0],
        },
        index=pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10"]),
    )
    assert store.upsert_prices("goog", frame, "test") == 2
    out = store.prices("GOOG")
    assert list(out["adj_close"]) == [99.0, 100.0]
    assert isinstance(out.index, pd.DatetimeIndex)
    assert pd.isna(out["volume"].iloc[1])
    first, last, _ = store.price_coverage("GOOG")
    assert (first, last) == (date(2026, 12, 8), date(2026, 12, 9))
    assert len(store.prices("GOOG", start=date(2026, 12, 9))) == 1


def test_cache_respects_max_age():
    store = Store(":memory:")
    assert store.cache_get("profile", "GOOG") is None
    store.cache_put("profile", "GOOG", {"sector": "Communication Services"})
    assert store.cache_get("profile", "GOOG", timedelta(days=1)) == {
        "sector": "Communication Services"
    }
    assert store.cache_get("profile", "GOOG", timedelta(seconds=-1)) is None
    assert store.cache_age("profile", "GOOG") < timedelta(minutes=1)


def test_events_filtering():
    store = Store(":memory:")
    d = date(2027, 1, 28)
    events = [
        Event.build(
            dedupe_key="earn:GOOG:2026-12",
            type=EventType.EARNINGS,
            symbol="goog",
            symbols=["GOOG", "GOOGL"],
            date=d,
            title="GOOG earnings",
            source="test",
            severity=EventSeverity.MEDIUM,
        ),
        Event.build(
            dedupe_key="macro:FED:FOMC:2027-01-28",
            type=EventType.MACRO,
            date=d,
            title="FOMC decision",
            source="test",
            severity=EventSeverity.HIGH,
        ),
        Event.build(
            dedupe_key="earn:NVDA:2027-01",
            type=EventType.EARNINGS,
            symbol="NVDA",
            date=d,
            title="NVDA earnings",
            source="test",
        ),
    ]
    assert events[0].symbol == "GOOG" and events[2].symbols == ["NVDA"]
    assert events[0].id == Event.id_for("earn:GOOG:2026-12")
    assert store.upsert_events(events) == 3
    assert store.upsert_events(events) == 3  # idempotent
    assert len(store.events()) == 3
    assert {e.title for e in store.events(symbols=["goog"])} == {"GOOG earnings", "FOMC decision"}
    # Share classes: an event for GOOG also applies to a holder of GOOGL.
    assert [e.title for e in store.events(symbols=["GOOGL"], include_market_wide=False)] == [
        "GOOG earnings"
    ]
    assert [e.title for e in store.events(symbols=[])] == ["FOMC decision"]
    assert len(store.events(include_market_wide=False)) == 2
    assert len(store.events(types=[EventType.MACRO])) == 1
    assert store.events(start=date(2027, 2, 1)) == []
    assert [e.title for e in store.events(min_severity=EventSeverity.HIGH)] == ["FOMC decision"]
    assert store.get_event(events[1].id).title == "FOMC decision"


def test_runs_findings_and_outcomes():
    store = Store(":memory:")
    run = store.create_run(RunKind.WEEKLY, account_id="U0000000", as_of=date(2026, 12, 11))
    assert store.latest_run() is None  # still running
    run.status = RunStatus.OK
    run.finished_at = NOW
    store.save_run(run)
    store.save_facts(run.id, {"exposure": {"sector": {"Technology": {"weight": 0.4}}}})
    store.save_report(run.id, {"headline": "ok"})
    assert store.latest_run().id == run.id
    assert store.facts(run.id)["exposure"]["sector"]["Technology"]["weight"] == 0.4
    assert store.report(run.id) == {"headline": "ok"}
    assert store.latest_run(kinds=[RunKind.DAILY]) is None

    spec = VerificationSpec(
        metric=Metric.RELATIVE_RETURN,
        subject="GOOG",
        benchmark="QQQ",
        comparator=Comparator.LT,
        threshold=-0.05,
        horizon_days=30,
        start_date=date(2026, 11, 1),
        statement="GOOG underperforms QQQ by more than 5% within 30 days",
    )
    assert spec.due_date == date(2026, 12, 1)
    due = Finding(
        id="f1",
        run_id=run.id,
        created_at=NOW,
        agent="risk",
        kind=FindingKind.RISK,
        severity=Severity.WARNING,
        title="t",
        body="b",
        verification=spec,
    )
    undated = Finding(
        id="f2",
        run_id=run.id,
        created_at=NOW,
        agent="rules",
        kind=FindingKind.HOUSEKEEPING,
        severity=Severity.INFO,
        title="t",
        body="b",
    )
    assert store.save_findings([due, undated]) == 2
    assert {f.id for f in store.findings(run_id=run.id)} == {"f1", "f2"}
    to_score = store.findings(due_on_or_before=date(2026, 12, 12), unscored_only=True)
    assert [f.id for f in to_score] == ["f1"]
    store.save_outcome(
        FindingOutcome(
            finding_id="f1", scored_at=NOW, result=OutcomeResult.HIT, observed_value=-0.07
        )
    )
    assert store.findings(due_on_or_before=date(2026, 12, 12), unscored_only=True) == []
    assert store.get_outcome("f1").result is OutcomeResult.HIT
    assert store.set_finding_status("f2", FindingStatus.DISMISSED)
    assert [f.id for f in store.findings(statuses=[FindingStatus.OPEN])] == ["f1"]
    assert not store.set_finding_status("missing", FindingStatus.DISMISSED)
    assert Severity.CRITICAL.rank > Severity.WATCH.rank


def test_thesis_crud():
    store = Store(":memory:")
    thesis = Thesis(
        id="th1",
        symbol="goog",
        created_at=NOW,
        updated_at=NOW,
        start_date=date(2026, 6, 1),
        summary="Search cash flow funds AI capex.",
    )
    store.save_thesis(thesis)
    assert store.theses(symbol="GOOG")[0].id == "th1"
    thesis.active = False
    store.save_thesis(thesis)
    assert store.theses() == []
    assert len(store.theses(active_only=False)) == 1
    store.delete_thesis("th1")
    assert store.get_thesis("th1") is None


def test_file_store_persists_and_migrates_once(tmp_path):
    path = tmp_path / "nested" / "pfr.sqlite"
    Store(path).cache_put("ns", "k", [1, 2])
    reopened = Store(path)
    assert reopened.cache_get("ns", "k") == [1, 2]
    assert reopened.schema_version == 1


# -- the data folder is private ---------------------------------------------------
# The database holds the account number, positions, trades and theses; SETUP.md
# and PRIVACY.md promise the data folder is readable only by its owner.


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _hold_open(path) -> sqlite3.Connection:
    """A second connection keeps the -wal and -shm files on disk."""
    holder = sqlite3.connect(path)
    holder.execute("SELECT count(*) FROM cache").fetchone()
    return holder


SIDE_FILES = ("pfr.sqlite", "pfr.sqlite-wal", "pfr.sqlite-shm")


def test_new_database_and_wal_files_are_owner_only(tmp_path):
    home = tmp_path / "home"
    store = Store(home / "pfr.sqlite")
    holder = _hold_open(home / "pfr.sqlite")
    try:
        store.cache_put("ns", "k", [1])
        assert _mode(home) == 0o700
        for name in SIDE_FILES:
            assert _mode(home / name) == 0o600, name
    finally:
        holder.close()


def test_existing_open_folder_and_database_are_tightened(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    Store(home / "pfr.sqlite").cache_put("ns", "k", [1])
    holder = _hold_open(home / "pfr.sqlite")
    try:
        for name in SIDE_FILES:
            os.chmod(home / name, 0o644)
        os.chmod(home, 0o755)
        reopened = Store(home / "pfr.sqlite")
        assert reopened.cache_get("ns", "k") == [1]
        assert _mode(home) == 0o700
        for name in SIDE_FILES:
            assert _mode(home / name) == 0o600, name
    finally:
        holder.close()


def test_hand_written_config_is_tightened_on_load(tmp_path, caplog):
    path = Config.path_in(tmp_path)
    path.write_text('[general]\nlanguage = "zh"\n', "utf-8")
    os.chmod(path, 0o644)
    with caplog.at_level(logging.WARNING):
        assert Config.load(tmp_path).general.language == "zh"
    assert _mode(path) == 0o600
    assert "config.toml" in caplog.text


# -- a broken config.toml gives a short error without the values ----------------


def test_invalid_config_names_the_field_but_not_the_value(tmp_path):
    secret = "987654321098765432109876"
    Config.path_in(tmp_path).write_text(
        f'[general]\nlanguage = "fr"\n\n[broker.ibkr_flex]\ntoken = {secret}\n', "utf-8"
    )
    with pytest.raises(ConfigError) as caught:
        Config.load(tmp_path)
    text = str(caught.value)
    assert "general.language" in text and "broker.ibkr_flex.token" in text
    assert str(Config.path_in(tmp_path)) in text
    assert secret not in text and "'fr'" not in text and "input" not in text
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert secret not in "".join(traceback.format_exception(caught.value))


def test_toml_syntax_error_is_a_config_error(tmp_path):
    Config.path_in(tmp_path).write_text('[general\nlanguage = "en"\n', "utf-8")
    with pytest.raises(ConfigError) as caught:
        Config.load(tmp_path)
    assert "line 1" in str(caught.value)
    assert caught.value.problems


def test_saving_the_config_makes_an_existing_open_folder_private(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    os.chmod(home, 0o755)
    path = Config().save(home)
    assert _mode(home) == 0o700 and _mode(path) == 0o600
    fresh = tmp_path / "fresh" / "home"
    Config().save(fresh)
    assert _mode(fresh) == 0o700


def _finding(fid: str, run_id: str, key: str | None, created: datetime, **kw) -> Finding:
    spec = VerificationSpec(
        metric=Metric.TOTAL_RETURN,
        subject="GOOG",
        comparator=Comparator.LT,
        threshold=-0.1,
        horizon_days=30,
        start_date=created.date(),
        statement="GOOG falls more than 10% within 30 days (synthetic).",
    )
    return Finding(
        id=fid,
        run_id=run_id,
        created_at=created,
        agent=kw.pop("agent", "rules"),
        kind=FindingKind.RISK,
        severity=Severity.WATCH,
        title=f"Finding {fid}",
        body="Synthetic.",
        dedupe_key=key,
        verification=spec,
        **kw,
    )


def test_supersede_older_marks_earlier_open_copies_of_the_same_issue():
    store = Store(":memory:")
    day1, day2, day3 = NOW - timedelta(days=2), NOW - timedelta(days=1), NOW
    store.save_findings(
        [
            _finding("a1", "run1", "issue-a", day1),
            _finding("b1", "run1", "issue-b", day1),
            _finding("n1", "run1", None, day1),
            _finding("k1", "run1", "issue-k", day1, status=FindingStatus.ACKNOWLEDGED),
            _finding("a2", "run2", "issue-a", day2),
            _finding("k2", "run2", "issue-k", day2),
            _finding("n2", "run2", None, day2),
            _finding("a3", "run3", "issue-a", day3),  # a later run: never touched
        ]
    )
    assert store.supersede_older("run2") == 1
    assert store.get_finding("a1").status is FindingStatus.SUPERSEDED
    assert store.get_finding("b1").status is FindingStatus.OPEN  # not raised again
    assert store.get_finding("n1").status is FindingStatus.OPEN  # no key, no match
    assert store.get_finding("k1").status is FindingStatus.ACKNOWLEDGED  # the user's status
    assert store.get_finding("a3").status is FindingStatus.OPEN
    assert store.get_finding("a2").status is FindingStatus.OPEN
    # The superseded row keeps its verification and is still due for scoring.
    due = store.findings(due_on_or_before=NOW.date() + timedelta(days=60), unscored_only=True)
    assert "a1" in {f.id for f in due}
    assert store.get_finding("a1").verification is not None
    # Filters: the open list shows the issue once, "superseded" is its own value.
    open_a = store.findings(statuses=[FindingStatus.OPEN], dedupe_key="issue-a")
    assert [f.id for f in open_a] == ["a3", "a2"]
    assert store.supersede_older("run3") == 1
    assert [f.id for f in store.findings(statuses=[FindingStatus.OPEN], dedupe_key="issue-a")] == [
        "a3"
    ]
    assert {f.id for f in store.findings(statuses=[FindingStatus.SUPERSEDED])} == {"a1", "a2"}
    assert store.supersede_older("no-such-run") == 0


def test_supersede_older_replaces_everything_an_agent_that_ran_again_said_before():
    store = Store(":memory:")
    day1, day2 = NOW - timedelta(days=1), NOW
    store.save_findings(
        [
            # Run 1: an agent phrased an issue one way; a rule alert that no longer applies.
            _finding("risk1", "run1", "risk:one-wording", day1, agent="portfolio_risk"),
            _finding("hedge1", "run1", "hedge:gld", day1, agent="hedge"),
            _finding("rule1", "run1", "rule:gone", day1),
            _finding(
                "ack1",
                "run1",
                "risk:acked",
                day1,
                agent="portfolio_risk",
                status=FindingStatus.ACKNOWLEDGED,
            ),
            # Run 2: the same agent words it differently, so the keys do not match.
            _finding("risk2", "run2", "risk:another-wording", day2, agent="portfolio_risk"),
            _finding("rule2", "run2", "rule:new", day2),
        ]
    )
    # The rule checks and the portfolio_risk agent ran in run 2; the hedge agent did not.
    assert store.supersede_older("run2", agents={"rules", "portfolio_risk"}) == 2
    assert store.get_finding("risk1").status is FindingStatus.SUPERSEDED
    assert store.get_finding("rule1").status is FindingStatus.SUPERSEDED
    assert store.get_finding("hedge1").status is FindingStatus.OPEN
    assert store.get_finding("ack1").status is FindingStatus.ACKNOWLEDGED
    assert {f.id for f in store.findings(statuses=[FindingStatus.OPEN])} == {
        "risk2",
        "rule2",
        "hedge1",
    }
    # Kinds named in keep_kinds are replaced by key only.
    store.save_findings([_finding("rule3", "run3", "rule:newer", NOW + timedelta(hours=1))])
    assert store.supersede_older("run3", agents={"rules"}, keep_kinds=[FindingKind.RISK]) == 0
    assert store.get_finding("rule2").status is FindingStatus.OPEN
    # A run with no findings of its own replaces nothing.
    assert store.supersede_older("empty-run", agents={"rules"}) == 0


def test_llm_call_cost_basis_defaults_to_none_for_old_rows():
    from portfolio_reviewer.store.db import LLMCallRecord

    store = Store(":memory:")
    old = {
        "id": "c1",
        "agent": "events",
        "backend": "claude_code",
        "started_at": NOW.isoformat(),
        "duration_s": 1.0,
        "ok": True,
        "cost_usd": 0.01,
    }
    with store._conn() as c:  # a row written before the field existed
        c.execute(
            "INSERT INTO llm_calls VALUES (?, ?, ?, ?)",
            ("c1", None, NOW.isoformat(), json.dumps(old)),
        )
    store.log_llm_call(
        LLMCallRecord(
            id="c2",
            agent="critic",
            backend="claude_code",
            started_at=NOW + timedelta(seconds=1),
            duration_s=1.0,
            ok=True,
            cost_usd=0.02,
            cost_basis="estimate",
        )
    )
    calls = {r.id: r for r in store.llm_calls()}
    assert calls["c1"].cost_basis == "none"
    assert (calls["c2"].cost_usd, calls["c2"].cost_basis) == (0.02, "estimate")
    with pytest.raises(ValueError):
        LLMCallRecord(
            id="c3", agent="x", backend="y", started_at=NOW, duration_s=0, ok=True,
            cost_basis="guess",
        )  # fmt: skip


def test_account_traits_and_setting_round_trip(tmp_path):
    from portfolio_reviewer.models import AccountTraits

    snap = _snapshot(date(2026, 12, 11)).model_copy(
        update={"account": AccountTraits(capability="margin", is_ira=False, ib_entity="IBLLC-US")}
    )
    store = Store(":memory:")
    store.save_statement(BrokerStatement(snapshot=snap))
    back = store.latest_snapshot()
    assert back.account == snap.account and back.account.customer_type is None
    assert _snapshot(date(2026, 12, 11)).account is None  # CSV: nothing reported

    config = Config()
    assert (config.account.capability, config.account.is_ira) == ("unknown", "unknown")
    config.account.capability = "cash"
    config.account.is_ira = "yes"
    config.save(tmp_path)
    loaded = Config.load(tmp_path)
    assert (loaded.account.capability, loaded.account.is_ira) == ("cash", "yes")
    (tmp_path / "config.toml").write_text('[account]\ncapability = "portfolio"\n', "utf-8")
    with pytest.raises(ConfigError, match="account.capability"):
        Config.load(tmp_path)
