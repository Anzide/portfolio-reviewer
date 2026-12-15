"""Interactive Brokers Flex Web Service (read-only).

Two ways in:

* ``IBKRFlexAdapter`` calls the Flex Web Service v3: ``SendRequest`` (token +
  Query ID) returns a reference code, then ``GetStatement`` is polled until the
  Activity Flex statement is ready.
* ``IBKRFlexFileAdapter`` reads a Flex XML file the user downloaded by hand.

Both hand the XML to ``parse_flex_statement``, a tolerant parser on
``defusedxml``.

Safety rules that shape the client (user-facing summary in docs/SETUP.md,
section 1.6 "Good to know"):

* IBKR allows 1 request per second and 10 per minute per token, shared by both
  endpoints. ``FLEX_HOST_POLICY`` keeps under that (8 per minute).
* Failed requests count toward an IP-wide lockout (error 1025) that lasts for
  hours. So the token and Query ID are checked locally before any call,
  configuration errors (1010-1017, 1020) are never retried, and a persisted
  ``FlexGuard`` refuses further calls until the configuration changes (or, for
  1025, until a cool-down has passed). Every sync, from the scheduler, the
  command line or the web app, goes through the same guard.
* The token travels in the query string. It is registered with ``net.Http`` as
  a secret, so it never appears in an error message or a log line.

Parser rules:

* Unknown sections, attributes and enum values are skipped and listed in
  ``BrokerStatement.warnings``; the statement is still returned.
* Personal fields (name, addresses, e-mail, date of birth) are never read, even
  when the query includes them. Deposit and withdrawal descriptions, which can
  carry bank or person names, are replaced by a neutral text.
* Accepted date formats: ``yyyyMMdd`` and ``yyyy-MM-dd``. Accepted time formats:
  ``HHmmss`` and ``HH:mm:ss``, each with or without a trailing time-zone
  abbreviation (``EST``/``EDT``/...). The date/time separator may be ``;``,
  ``,``, a space or nothing: with these fixed-width date formats every
  separator is unambiguous. Ambiguous date formats (``MM/dd/yyyy``,
  ``dd/MM/yyyy``, two-digit years, ``dd-MMM-yy``) are refused. Times without a
  zone are taken as US Eastern (``America/New_York``) and converted to UTC.
* Flex has no margin-requirement data, so the margin fields of
  ``AccountSummary`` stay ``None``.
* ``PortfolioSnapshot.account`` comes from ``AccountInformation``
  (``accountCapabilities``, ``customerType``/``accountType``, ``ibEntity``; see
  ``flex_account_profile``). Without that section it is ``None``.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element, ParseError
from zoneinfo import ZoneInfo

import defusedxml.ElementTree as DET
from defusedxml import DefusedXmlException
from pydantic import ValidationError

from .. import __version__
from ..i18n import Text, tr
from ..models import (
    AccountSummary,
    AccountTraits,
    AssetClass,
    BrokerStatement,
    CashBalance,
    CashTransaction,
    CashTransactionType,
    DividendAccrual,
    Instrument,
    Lot,
    Model,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)
from ..net import HostPaused, HostPolicy, Http, HttpError
from .base import BrokerError

log = logging.getLogger(__name__)

SOURCE = "ibkr_flex"
FILE_SOURCE = "ibkr_flex_file"  # a Flex XML file the user downloaded or uploaded
DEFAULT_BASE_URL = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService"
FLEX_USER_AGENT = (
    f"PortfolioReviewer/{__version__} Python/{sys.version_info.major}.{sys.version_info.minor}"
)
# 1 request/s and 10/min per token according to IBKR; stay under both. Timeouts
# are generous because a year of executions can be several MB.
FLEX_HOST_POLICY = HostPolicy(
    min_interval_s=1.1,
    max_per_minute=8,
    user_agent=FLEX_USER_AGENT,
    timeout_s=30.0,
    max_retries=1,
    breaker_threshold=3,
    breaker_cooldown_s=900.0,
)
EASTERN = ZoneInfo("America/New_York")
MAX_RANGE_DAYS = 365  # fd/td at most 365 days apart (IBKR limit)
LOCKOUT_COOLDOWN = timedelta(hours=6)  # after 1025; IBKR does not say how long it lasts
PROTOCOL_COOLDOWN = timedelta(hours=1)  # after 1017 or an unknown error code

# IBKR Flex Web Service error codes, grouped by how the client reacts.
TRANSIENT_CODES = frozenset({1001, 1009, 1021})
IN_PROGRESS_CODES = frozenset({1019})
THROTTLE_CODES = frozenset({1018})
NOT_READY_CODES = frozenset({1003, 1004, 1005, 1006, 1007, 1008})
CONFIG_CODES = frozenset({1010, 1011, 1012, 1013, 1014, 1015, 1016, 1020})
PROTOCOL_CODES = frozenset({1017})
LOCKOUT_CODES = frozenset({1025})

_TOKEN_RE = re.compile(r"^\d{16,32}$")  # IBKR's documented example has 24 digits
_QUERY_ID_RE = re.compile(r"^\d{1,12}$")
_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z]{0,4}\d{4,}$")  # U1234567, DU1234567, F1234567
_DATE8 = re.compile(r"^\d{8}$")
_DATE10 = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(
    r"^(?P<date>\d{8}|\d{4}-\d{2}-\d{2})"
    r"(?:[;, ]?(?P<time>\d{6}|\d{2}:\d{2}:\d{2}))?"
    r"(?:\s*(?P<tz>[A-Za-z]{1,5}|[+-]\d{2}:?\d{2}))?$"
)
# OCC option symbol: root (space-padded to 6 in Flex), YYMMDD, C/P, strike x 1000.
_OCC_SYMBOL_RE = re.compile(r"^(?P<root>[A-Z0-9./]{1,6})\s*\d{6}[CP]\d{8}$")
# Fixed offsets of the abbreviations a Flex "... TimeZone" time format can carry.
# An abbreviation names a fixed offset (EST is always UTC-5), so no DST lookup.
_TZ_OFFSETS: dict[str, float] = {
    "UTC": 0, "GMT": 0, "Z": 0, "WET": 0, "WEST": 1, "BST": 1, "CET": 1, "CEST": 2,
    "MET": 1, "MEST": 2, "EET": 2, "EEST": 3, "MSK": 3, "HKT": 8, "SGT": 8, "CST": -6,
    "CDT": -5, "EST": -5, "EDT": -4, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
    "JST": 9, "KST": 9, "AEST": 10, "AEDT": 11, "NZST": 12, "NZDT": 13,
}  # fmt: skip


# ---------------------------------------------------------------------------
# Messages (English and Chinese)
# ---------------------------------------------------------------------------

_SETTINGS_EN = "Settings > Broker"
_SETTINGS_ZH = "设置 > 券商"
_PORTAL_EN = "IBKR portal: Performance & Reports > Flex Queries"
_PORTAL_ZH = "IBKR 网页端：Performance & Reports > Flex Queries"
_LOCKOUT_EN = (
    " The app will not contact IBKR again until you change the setting, because repeated "
    "failed requests make IBKR lock out this computer's IP address for hours."
)
_LOCKOUT_ZH = (
    "在你修改这项设置之前，本应用不会再向 IBKR 发请求："
    "连续失败的请求会让 IBKR 把本机 IP 封锁数小时。"
)

MESSAGES: dict[str, Text] = {
    # -- settings checked before any request ---------------------------------
    "no_token": {
        "en": f"No Flex Web Service token is set. In the {_PORTAL_EN} > Flex Web Service "
        f"Configuration, turn the service on, copy the current token and paste it in "
        f"{_SETTINGS_EN}.",
        "zh": f"尚未填写 Flex Web Service token。在 {_PORTAL_ZH} > Flex Web Service Configuration "
        f"中启用该服务，复制当前 token，粘贴到「{_SETTINGS_ZH}」。",
    },
    "bad_token": {
        "en": f"The Flex token in {_SETTINGS_EN} does not look right: IBKR tokens are a long "
        "string of digits (about 24). Copy it again from Flex Web Service Configuration. The "
        "app did not send it, because rejected tokens count toward IBKR's IP lockout.",
        "zh": f"「{_SETTINGS_ZH}」中的 Flex token 格式不对：IBKR 的 token 是一长串数字（"
        "约 24 位）。"
        "请在 Flex Web Service Configuration 中重新复制。本应用没有发送它，因为被拒绝的 token "
        "会计入 IBKR 的 IP 封锁次数。",
    },
    "no_query": {
        "en": f"No Flex Query ID is set. In the {_PORTAL_EN}, click the info (i) icon next to "
        f"your Activity Flex Query, copy the Query ID and paste it in {_SETTINGS_EN}.",
        "zh": f"尚未填写 Flex Query ID。在 {_PORTAL_ZH} 中点击 Activity Flex Query 旁的 (i) 图标，"
        f"复制 Query ID，粘贴到「{_SETTINGS_ZH}」。",
    },
    "bad_query": {
        "en": f"The Flex Query ID in {_SETTINGS_EN} should contain digits only. Copy it from "
        "the info (i) icon next to your Activity Flex Query.",
        "zh": f"「{_SETTINGS_ZH}」中的 Flex Query ID 应只包含数字。请从 Activity Flex Query 旁的 "
        "(i) 图标处复制。",
    },
    "bad_range": {
        "en": "The statement period {start} to {end} cannot be requested: {reason}.",
        "zh": "无法请求 {start} 至 {end} 的对账单：{reason}。",
    },
    "range_order": {"en": "the start is after the end", "zh": "开始日期晚于结束日期"},
    "range_long": {
        "en": "IBKR allows at most 365 days per request",
        "zh": "IBKR 每次请求最多 365 天",
    },
    "range_future": {"en": "the end date is in the future", "zh": "结束日期在未来"},
    "bad_base_url": {
        "en": "The Flex Web Service address must start with https://. Restore the default "
        "address in settings.",
        "zh": "Flex Web Service 地址必须以 https:// 开头。请在设置中恢复默认地址。",
    },
    # -- guard ----------------------------------------------------------------
    "blocked": {
        "en": "Flex sync is paused because IBKR rejected the last request (error {code}). "
        "{reason} After fixing it, press Retry on the setup page to allow one new attempt "
        "(entering a different token or Query ID also allows one).",
        "zh": "IBKR 拒绝了上一次请求（错误 {code}），Flex 同步已暂停。{reason}"
        "修正后，请在设置页点「重试」，以允许再试一次（填入新的 token 或 Query ID 也可以）。",
    },
    "blocked_lockout": {
        "en": "IBKR has locked out Flex requests from this computer's IP address after too "
        "many failed attempts (error 1025). The app will not contact IBKR before {until}. "
        f"Meanwhile check the token and Query ID in {_SETTINGS_EN}.",
        "zh": "失败次数过多，IBKR 已封锁本机 IP 的 Flex 请求（错误 1025）。{until} 之前本应用不会"
        f"再联系 IBKR。在此期间请检查「{_SETTINGS_ZH}」中的 token 和 Query ID。",
    },
    # -- IBKR error codes -----------------------------------------------------
    "code_1010": {
        "en": "The Query ID belongs to a legacy Flex Query, which IBKR no longer supports. "
        "Create an Activity Flex Query as described on the setup page and enter its Query ID."
        + _LOCKOUT_EN,
        "zh": "该 Query ID 属于旧版 Flex Query，IBKR 已不再支持。请按设置页的步骤新建 Activity "
        "Flex Query，并填入新的 Query ID。" + _LOCKOUT_ZH,
    },
    "code_1011": {
        "en": f"The Flex Web Service is turned off for this account. In the {_PORTAL_EN} > "
        "Flex Web Service Configuration, turn on Flex Web Service Status and save." + _LOCKOUT_EN,
        "zh": f"此账户未启用 Flex Web Service。在 {_PORTAL_ZH} > Flex Web Service Configuration "
        "中打开 Flex Web Service Status 并保存。" + _LOCKOUT_ZH,
    },
    "code_1012": {
        "en": f"The Flex token has expired. In the {_PORTAL_EN} > Flex Web Service "
        "Configuration, click Generate A New Token (choose the longest expiry, 1 year), and "
        f"paste the new token in {_SETTINGS_EN}." + _LOCKOUT_EN,
        "zh": f"Flex token 已过期。在 {_PORTAL_ZH} > Flex Web Service Configuration 中点击 "
        f"Generate A New Token（有效期选最长的 1 年），把新 token 粘贴到「{_SETTINGS_ZH}」。"
        + _LOCKOUT_ZH,
    },
    "code_1013": {
        "en": "The Flex token only works from another IP address (Valid For IP Address was set "
        "when it was created). Generate a new token and leave Valid For IP Address empty, "
        f"then paste it in {_SETTINGS_EN}." + _LOCKOUT_EN,
        "zh": "该 Flex token 只能从另一个 IP 地址使用（创建时填写了 Valid For IP Address）。请重新"
        f"生成 token，并将 Valid For IP Address 留空，然后粘贴到「{_SETTINGS_ZH}」。" + _LOCKOUT_ZH,
    },
    "code_1014": {
        "en": "IBKR does not know this Query ID for this token. Check the Query ID (info (i) "
        "icon next to the query). If you have several accounts, the query must have been "
        "created under the same account selection as the token's user." + _LOCKOUT_EN,
        "zh": "IBKR 认为此 token 下没有这个 Query ID。请核对 Query ID（查询旁的 (i) 图标）。若有"
        "多个账户，该查询必须在与 token 用户相同的账户选择下创建。" + _LOCKOUT_ZH,
    },
    "code_1015": {
        "en": "IBKR says the Flex token is invalid. Generating a new token replaces the old "
        "one, so copy the Current Token from Flex Web Service Configuration again and paste it "
        f"in {_SETTINGS_EN}." + _LOCKOUT_EN,
        "zh": "IBKR 认为该 Flex token 无效。生成新 token 会使旧 token 失效，请重新从 Flex Web "
        f"Service Configuration 复制 Current Token，粘贴到「{_SETTINGS_ZH}」。" + _LOCKOUT_ZH,
    },
    "code_1016": {
        "en": "IBKR says the account is invalid. Check that the account in the query's "
        "Delivery Configuration is open and that the token belongs to the same user."
        + _LOCKOUT_EN,
        "zh": "IBKR 认为账户无效。请确认查询 Delivery Configuration 中选择的账户仍然有效，且 token "
        "属于同一用户。" + _LOCKOUT_ZH,
    },
    "code_1017": {
        "en": "IBKR rejected the statement reference code. This is usually temporary; try "
        "again in an hour.",
        "zh": "IBKR 拒绝了对账单的引用编号。这通常是暂时的，请一小时后再试。",
    },
    "code_1020": {
        "en": "IBKR could not validate the request. This usually means the token or Query ID "
        f"is mistyped: copy both again into {_SETTINGS_EN}." + _LOCKOUT_EN,
        "zh": "IBKR 无法验证请求，通常是 token 或 Query ID 填错了。"
        f"请重新复制两者到「{_SETTINGS_ZH}」。" + _LOCKOUT_ZH,
    },
    "code_1025": {
        "en": "IBKR has locked out Flex requests from this computer's IP address after too "
        "many failed attempts (error 1025). The app will wait until {until} before trying "
        f"again. Meanwhile check the token and Query ID in {_SETTINGS_EN}.",
        "zh": "失败次数过多，IBKR 已封锁本机 IP 的 Flex 请求（错误 1025）。本应用将等到 {until} "
        f"后再尝试。在此期间请检查「{_SETTINGS_ZH}」中的 token 和 Query ID。",
    },
    "code_unknown": {
        "en": "IBKR answered with error {code} ({message}), which the app does not know. It "
        "will not retry for an hour. If it persists, check the token and Query ID.",
        "zh": "IBKR 返回了本应用不认识的错误 {code}（{message}）。一小时内不会重试。若反复出现，"
        "请检查 token 和 Query ID。",
    },
    "not_ready": {
        "en": "IBKR has not finished preparing the statement yet (error {code}: {message}). "
        "Activity statements are usually ready after midnight US Eastern time. Nothing needs "
        "to change; try again later.",
        "zh": "IBKR 尚未准备好对账单（错误 {code}：{message}）。Activity 对账单通常在美东时间午夜后"
        "就绪。无需修改设置，请稍后再试。",
    },
    "unavailable": {
        "en": "IBKR has no statement for {start} to {end} (error 1003). Check that the account "
        "was open in that period and that the query's Delivery Configuration includes it.",
        "zh": "IBKR 没有 {start} 至 {end} 的对账单（错误 1003）。请确认该账户在此期间已开立，且查询"
        "的 Delivery Configuration 包含该账户。",
    },
    "transient": {
        "en": "IBKR could not produce the statement right now (error {code}). Try again in a "
        "few minutes.",
        "zh": "IBKR 暂时无法生成对账单（错误 {code}）。请几分钟后再试。",
    },
    "throttled": {
        "en": "IBKR is rate-limiting this token (error 1018: at most 1 request per second and "
        "10 per minute). Wait a minute and try again, and do not run another program with the "
        "same token at the same time.",
        "zh": "IBKR 正在限制此 token 的请求频率（错误 1018：每秒最多 1 次、每分钟最多 10"
        " 次）。请等一"
        "分钟再试，并且不要同时用同一 token 运行其他程序。",
    },
    "poll_timeout": {
        "en": "IBKR was still generating the statement after {polls} checks. Large statements "
        "take longer: try again in a few minutes. If this keeps happening, log in to the IBKR "
        "portal once (users report this helps) or shorten the period.",
        "zh": "检查 {polls} 次后，IBKR 仍在生成对账单。较大的对账单需要更久，请几分钟后再试。若反复"
        "出现，可先登录一次 IBKR 网页端（有用户反映有效），或缩短期间。",
    },
    "old_format": {
        "en": "IBKR answered in the old version-2 format ({message}). The request must use "
        "version 3: restore the default Flex Web Service address in settings.",
        "zh": "IBKR 以旧的第 2 版格式回复（{message}）。请求必须使用第 3 版：请在设置中恢复默认的 "
        "Flex Web Service 地址。",
    },
    "bad_status": {
        "en": "IBKR's answer could not be understood (no reference code and no error code).",
        "zh": "无法理解 IBKR 的回复（既没有引用编号，也没有错误代码）。",
    },
    "http_403": {
        "en": "IBKR refused the connection (HTTP 403). Usually a proxy, VPN or firewall "
        "removed the request's User-Agent header, or IBKR blocks this network. Try again "
        "without the proxy or VPN.",
        "zh": "IBKR 拒绝了连接（HTTP 403）。通常是代理、VPN 或防火墙去掉了请求的 User-Agent 头，或 "
        "IBKR 屏蔽了当前网络。请关闭代理或 VPN 后再试。",
    },
    "http_error": {
        "en": "Could not reach IBKR ({reason}). Check the internet connection and try again.",
        "zh": "无法连接 IBKR（{reason}）。请检查网络连接后再试。",
    },
    "host_paused": {
        "en": "The app stopped contacting IBKR for a while after several failed connections. "
        "Try again in 15 minutes.",
        "zh": "多次连接失败后，本应用暂停联系 IBKR。请 15 分钟后再试。",
    },
    # -- statement content -----------------------------------------------------
    "empty": {
        "en": "The statement is empty. Download it again as XML from the "
        f"{_PORTAL_EN} page.",
        "zh": f"对账单为空。请在 {_PORTAL_ZH} 页面重新以 XML 格式下载。",
    },
    "not_xml_csv": {
        "en": f"The statement is in CSV or text format. In the {_PORTAL_EN}, edit the Activity "
        "Flex Query, set Delivery Configuration > Format to XML, and save.",
        "zh": f"对账单是 CSV 或文本格式。在 {_PORTAL_ZH} 中编辑 Activity Flex Query，把 Delivery "
        "Configuration > Format 改为 XML 并保存。",
    },
    "not_statement_file": {
        "en": "This file is not a Flex XML statement (it looks like a PDF, a spreadsheet or a "
        f"compressed file). In the {_PORTAL_EN}, run the Activity Flex Query with Format XML "
        "and import the file it produces.",
        "zh": "该文件不是 Flex XML 对账单（看起来是 PDF、电子表格或压缩文件）。请在 "
        f"{_PORTAL_ZH} 中以 Format XML 运行 Activity Flex Query，并导入生成的文件。",
    },
    "not_xml": {
        "en": "The statement is not valid XML ({reason}). Download it again as XML; if you "
        "edited the file, use the original.",
        "zh": "对账单不是有效的 XML（{reason}）。请重新以 XML 格式下载；如果修改过文件，"
        "请改用原文件。",
    },
    "html": {
        "en": "IBKR returned a web page instead of a statement. The service may be down for "
        "maintenance; try again later.",
        "zh": "IBKR 返回的是网页而不是对账单，服务可能在维护。请稍后再试。",
    },
    "html_file": {
        "en": "This file is a web page, not a Flex XML statement. In the "
        f"{_PORTAL_EN}, run the Activity Flex Query again with Format XML and import the file "
        "it produces.",
        "zh": f"该文件是网页，不是 Flex XML 对账单。请在 {_PORTAL_ZH} 中以 Format XML 重新运行 "
        "Activity Flex Query，并导入生成的文件。",
    },
    "unsafe_xml": {
        "en": "The file contains XML features (a DTD or entities) that a Flex statement never "
        "uses, so it was not read. Download the statement again from IBKR.",
        "zh": "文件含有 Flex 对账单不会使用的 XML 特性（DTD 或实体），因此未读取。请从 I"
        "BKR 重新下载。",
    },
    "wrong_root": {
        "en": "This is not an IBKR Flex statement (the document starts with <{root}>).",
        "zh": "这不是 IBKR Flex 对账单（文档以 <{root}> 开头）。",
    },
    "tcf": {
        "en": "This is a Trade Confirmation Flex Query. Portfolio Reviewer needs an Activity "
        "Flex Query: create one as described on the setup page and enter its Query ID.",
        "zh": "这是 Trade Confirmation Flex Query。Portfolio Reviewer 需要 Activity Flex Query："
        "请按设置页的步骤新建一个，并填入它的 Query ID。",
    },
    "no_statements": {
        "en": "The statement contains no account. In the query's Delivery Configuration, "
        "select your account under Accounts.",
        "zh": "对账单中没有任何账户。请在查询的 Delivery Configuration > Accounts 中选择你的账户。",
    },
    "multi_account": {
        "en": "The statement covers {count} accounts ({accounts}). Edit the query's Delivery "
        "Configuration so it includes one account, or create one query per account.",
        "zh": "对账单包含 {count} 个账户（{accounts}）。请修改查询的 Delivery Configuration，只选择"
        "一个账户，或为每个账户各建一个查询。",
    },
    "account_not_found": {
        "en": "Account {account} is not in the statement (it contains {accounts}).",
        "zh": "对账单中没有账户 {account}（其中只有 {accounts}）。",
    },
    "breakout_by_day": {
        "en": "The statement repeats account {account} {count} times (one block per day). In "
        "the query's General Configuration, set Breakout by Day to No.",
        "zh": "对账单把账户 {account} 重复了 {count} 次（每天一段）。请在查询的 General "
        "Configuration 中把 Breakout by Day 设为 No。",
    },
    "alias": {
        "en": "The statement shows '{value}' where IBKR's account ID (like U1234567) should be. "
        "In the query's General Configuration, set 'Display Account Alias in Place of Account "
        "ID' to No. If the query produces one consolidated statement for several accounts, "
        "select a single account instead.",
        "zh": "对账单在应为账户 ID（如 U1234567）的位置显示为「{value}」。请在查询的 General "
        "Configuration 中把「Display Account Alias in Place of Account ID」设为 No。若查询把多个"
        "账户合并成一份对账单，请改为只选一个账户。",
    },
    "date_format": {
        "en": "The statement uses a date or time format the app cannot read without guessing "
        "('{value}' in {field}). In the query's General Configuration set Date Format to "
        "yyyyMMdd (or yyyy-MM-dd), Time Format to HH:mm:ss TimeZone and Date/Time Separator "
        "to ; (semicolon).",
        "zh": "对账单使用了无法准确识别的日期或时间格式（{field} 中的「{value}」）。请在查询的 "
        "General Configuration 中把 Date Format 设为 yyyyMMdd（或 yyyy-MM-dd），Time Format 设为 "
        "HH:mm:ss TimeZone，Date/Time Separator 设为 ;（分号）。",
    },
    "missing_dates": {
        "en": "The statement has no period dates (fromDate/toDate). Download it again from "
        "IBKR without editing it.",
        "zh": "对账单缺少期间日期（fromDate/toDate）。请从 IBKR 重新下载，不要修改文件。",
    },
    "missing_positions": {
        "en": "The statement has no Open Positions section, but IBKR values the account's "
        "holdings at {value}. Edit the query: tick Open Positions, set its Options to Summary "
        "and Lot, and select all fields.",
        "zh": "对账单没有 Open Positions 部分，但 IBKR 显示账户持仓价值为 {value}。请编辑"
        "查询：勾选 "
        "Open Positions，Options 选 Summary 和 Lot，并勾选全部字段。",
    },
    "missing_nav": {
        "en": "The statement has neither 'Net Asset Value (NAV) in Base' nor 'Change in NAV', "
        "so the account value is unknown. Edit the query and tick Net Asset Value (NAV) in "
        "Base with all fields.",
        "zh": "对账单既没有「Net Asset Value (NAV) in Base」也没有「Change in NAV」，无法"
        "得知账户总值。"
        "请编辑查询，勾选 Net Asset Value (NAV) in Base 及其全部字段。",
    },
    "missing_cash": {
        "en": "The statement has no Cash Report, but the account holds {value} in cash. Edit "
        "the query: tick Cash Report with the options Currency Breakout and Base Currency "
        "Summary, and select all fields.",
        "zh": "对账单没有 Cash Report，但账户有 {value} 现金。请编辑查询：勾选 Cash Report，选项选 "
        "Currency Breakout 和 Base Currency Summary，并勾选全部字段。",
    },
    "missing_fx": {
        "en": "The statement gives no conversion rate from {currency} to {base}. Edit the "
        "query and tick Currency Conversion Rate with all fields.",
        "zh": "对账单没有 {currency} 兑 {base} 的汇率。请编辑查询，勾选 Currency Conversion Rate 及"
        "其全部字段。",
    },
    "missing_base_currency": {
        "en": "The statement does not say the account's base currency. Edit the query: tick "
        "Account Information and its Currency field.",
        "zh": "对账单没有注明账户的基础货币。请编辑查询：勾选 Account Information 及其 C"
        "urrency 字段。",
    },
    "file_missing": {
        "en": "Cannot read the Flex file {path}: {reason}.",
        "zh": "无法读取 Flex 文件 {path}：{reason}。",
    },
    "archive_failed": {
        "en": "The statement was received but could not be saved to {path} ({reason}). Check "
        "that the disk has space and that the app folder is writable, then sync again.",
        "zh": "已收到对账单，但无法保存到 {path}（{reason}）。请确认磁盘有空间、应用文件夹可写，"
        "然后重新同步。",
    },
    # -- warnings (kept in BrokerStatement.warnings) ------------------------------
    "w.unknown_section": {
        "en": "Skipped statement sections the app does not know: {names}.",
        "zh": "跳过了本应用不认识的对账单部分：{names}。",
    },
    "w.unknown_attrs": {
        "en": "Skipped fields the app does not know: {names}.",
        "zh": "跳过了本应用不认识的字段：{names}。",
    },
    "w.unknown_value": {
        "en": "Unknown value '{value}' in {element} {field}; treated as {fallback}.",
        "zh": "{element} 的 {field} 有未知取值「{value}」，按 {fallback} 处理。",
    },
    "w.message": {"en": "Note from IBKR: {text}", "zh": "IBKR 附注：{text}"},
    "w.no_type": {
        "en": "The statement does not say its query type; it was read as an Activity "
        "statement.",
        "zh": "对账单未注明查询类型，已按 Activity 对账单读取。",
    },
    "w.section_absent": {
        "en": "The statement has no {section} section. If the query does not include it, tick "
        "{portal} in the query; if there was simply no such activity, ignore this.",
        "zh": "对账单没有 {section} 部分。若查询未包含它，请在查询中勾选 {portal}；若只是期间内没有"
        "相关记录，可忽略。",
    },
    "w.no_lots": {
        "en": "Open Positions has no lot rows, so tax lots and holding periods are unknown. "
        "In the query, set the Open Positions Options to Summary and Lot.",
        "zh": "Open Positions 没有分批（lot）记录，因此无法得知税务批次和持有期。请在查询中把 Open "
        "Positions 的 Options 设为 Summary 和 Lot。",
    },
    "w.lots_only": {
        "en": "Open Positions has lot rows only; positions were added up from the lots. In the "
        "query, set the Open Positions Options to Summary and Lot.",
        "zh": "Open Positions 只有分批记录，持仓由各批次相加得出。请在查询中把 Open Positions 的 "
        "Options 设为 Summary 和 Lot。",
    },
    "w.fx_position": {
        "en": "Skipped {count} currency rows in Open Positions; cash comes from the Cash Report.",
        "zh": "跳过了 Open Positions 中 {count} 行外汇记录；现金以 Cash Report 为准。",
    },
    "w.canceled": {
        "en": "The statement includes {count} canceled trade rows; they were left out. In the "
        "query's General Configuration, set Include Canceled Trades to No.",
        "zh": "对账单包含 {count} 行已取消的交易，已略去。请在查询的 General Configuration 中把 "
        "Include Canceled Trades 设为 No。",
    },
    "w.duplicate": {
        "en": "Skipped {count} repeated {element} rows with the same transaction ID.",
        "zh": "跳过了 {count} 行交易编号重复的 {element} 记录。",
    },
    "w.corrections": {
        "en": "{count} trade corrections (TradeCorrect) are included. If the original trade "
        "was imported in an earlier sync, it is not removed automatically.",
        "zh": "包含 {count} 条交易更正（TradeCorrect）。若原交易已在之前的同步中导入，不"
        "会被自动删除。",
    },
    "w.period_mismatch": {
        "en": "IBKR returned the period {got_start} to {got_end} instead of the requested "
        "{want_start} to {want_end}. Older queries sometimes ignore the requested dates: "
        "recreate the Activity Flex Query in the IBKR portal.",
        "zh": "IBKR 返回的期间是 {got_start} 至 {got_end}，而不是请求的 {want_start} 至 {want_end}"
        "。"
        "旧查询有时会忽略请求的日期，请在 IBKR 网页端重新创建 Activity Flex Query。",
    },
    "w.no_currency_breakout": {
        "en": "The Cash Report has only the base-currency total, so cash is shown as one {base} "
        "balance. Tick the Cash Report options Currency Breakout and Base Currency Summary.",
        "zh": "Cash Report 只有基础货币合计，因此现金显示为一笔 {base} 余额。请勾选 Cash Report 的 "
        "Currency Breakout 和 Base Currency Summary 选项。",
    },
    "w.nav_mismatch": {
        "en": "Positions plus cash and accruals ({total}) differ from IBKR's net asset value "
        "({nav}) by {diff}. Some holdings may be missing from the statement.",
        "zh": "持仓、现金与应计项合计（{total}）与 IBKR 的资产净值（{nav}）相差 {diff}，对账单可能"
        "漏掉了部分持仓。",
    },
    "w.nav_fallback": {
        "en": "Net asset value comes from Change in NAV because the 'Net Asset Value (NAV) in "
        "Base' section is missing. Tick that section in the query.",
        "zh": "缺少「Net Asset Value (NAV) in Base」部分，资产净值取自 Change in NAV。请"
        "在查询中勾选"
        "该部分。",
    },
    "w.nav_date": {
        "en": "The latest net asset value row is for {got}, not the statement end {want}.",
        "zh": "最新的资产净值记录日期是 {got}，而不是对账单结束日 {want}。",
    },
    "w.cash_mismatch": {
        "en": "Cash per currency converted to {base} ({total}) differs from IBKR's total "
        "({ibkr}). The conversion rates in the statement may be incomplete.",
        "zh": "各币种现金折算成 {base} 后为 {total}，与 IBKR 的合计 {ibkr} 不一致，对账单"
        "中的汇率可能"
        "不完整。",
    },
    "w.bad_row": {
        "en": "Skipped a {element} row ({what}): {reason}.",
        "zh": "跳过了一行 {element}（{what}）：{reason}。",
    },
    "w.bad_value": {
        "en": "Could not read '{value}' in {element} {field}; left empty.",
        "zh": "无法读取 {element} 的 {field} 值「{value}」，已留空。",
    },
    "w.tz_unknown": {
        "en": "Unknown time-zone abbreviation '{tz}'; times were taken as US Eastern.",
        "zh": "未知的时区缩写「{tz}」，时间按美东时间处理。",
    },
    "w.commission_ccy": {
        "en": "The commission of trade {trade} is in {ccy}, not the trade currency {trade_ccy}, "
        "and no rate was found to convert it; it was left out of the trade.",
        "zh": "交易 {trade} 的佣金以 {ccy} 计，而不是交易货币 {trade_ccy}，且找不到换算汇率，因此未"
        "计入该交易。",
    },
    "w.no_underlying": {
        "en": "Some {element} option rows have no Underlying Symbol; the underlying was taken "
        "from the option symbol. Tick Underlying Symbol in the query's Open Positions and "
        "Trades sections.",
        "zh": "部分 {element} 期权记录没有 Underlying Symbol，标的已从期权代码中取得。请在查询的 "
        "Open Positions 和 Trades 部分勾选 Underlying Symbol。",
    },
    "w.nav_mtm_mode": {
        "en": "Change in NAV is in Mark-to-Market mode, so realized and unrealized P/L are not "
        "reported separately. In the query, set the Change in NAV Mode to Realized & "
        "Unrealized.",
        "zh": "Change in NAV 使用的是 Mark-to-Market 模式，没有分开列出已实现和未实现盈亏。请在"
        "查询中把 Change in NAV 的 Mode 设为 Realized & Unrealized。",
    },
    "w.short_flip": {
        "en": "{key}: the quantity was positive but the side says Short; it was read as short.",
        "zh": "{key}：数量为正，但方向标为 Short，已按空头处理。",
    },
    "w.no_fx_rate": {
        "en": "{what}: no rate to {base} for {currency}; 1.0 was used, so its value in {base} "
        "is wrong. Tick Currency Conversion Rate in the query.",
        "zh": "{what}：没有 {currency} 兑 {base} 的汇率，暂按 1.0 计算，因此其 {base} 金额不准确。"
        "请在查询中勾选 Currency Conversion Rate。",
    },
    # -- row-level reasons ---------------------------------------------------
    "r.no_symbol": {"en": "no symbol", "zh": "没有代码"},
    "r.no_quantity": {"en": "no quantity", "zh": "没有数量"},
    "r.no_price": {"en": "no price or value", "zh": "没有价格或市值"},
    "r.no_date": {"en": "no readable date", "zh": "没有可读的日期"},
    "r.no_cost": {"en": "no cost basis", "zh": "没有成本"},
    "r.no_amount": {"en": "no amount", "zh": "没有金额"},
    "r.duplicate_position": {"en": "a second summary row for the same holding", "zh": "同"
        "一持仓的第二条汇总记录"},
    "r.bad_level": {"en": "unknown level of detail '{value}'", "zh": "未知的明细级别「{value}」"},
    "deposit": {"en": "Deposit", "zh": "入金"},
    "withdrawal": {"en": "Withdrawal", "zh": "出金"},
}  # fmt: skip


class FlexError(BrokerError):
    """A ``BrokerError`` whose message exists in every supported language.

    ``messages`` maps language -> text, ``key`` names the message, ``code`` is
    the IBKR error code when there is one."""

    def __init__(
        self,
        key: str,
        /,
        *,
        lang: str = "en",
        retryable: bool = False,
        code: int | None = None,
        detail: str = "",
        **params: object,
    ):
        self.key = key
        self.code = code
        if code is not None:
            params.setdefault("code", code)
        # A parameter given as a ``Text`` (language -> text) is rendered per language.
        self.messages = {
            lng: tr(
                MESSAGES[key],
                lng,
                **{k: tr(v, lng) if isinstance(v, dict) else v for k, v in params.items()},
            )
            for lng in ("en", "zh")
        }
        super().__init__(
            self.messages.get(lang, self.messages["en"]), retryable=retryable, detail=detail
        )


def _text(message_key: str, lang: str, /, **params: object) -> str:
    return tr(MESSAGES[message_key], lang, **params)


# ---------------------------------------------------------------------------
# Setup steps shown by the setup page
# ---------------------------------------------------------------------------


class SetupStep(Model):
    """One step of the portal setup. ``title`` and each item map language -> text."""

    id: str
    title: dict[str, str]
    items: list[dict[str, str]]

    def render(self, lang: str = "en") -> tuple[str, list[str]]:
        return tr(self.title, lang), [tr(item, lang) for item in self.items]


def _step(id_: str, title: tuple[str, str], *items: tuple[str, str]) -> SetupStep:
    return SetupStep(
        id=id_,
        title={"en": title[0], "zh": title[1]},
        items=[{"en": en, "zh": zh} for en, zh in items],
    )


FLEX_SETUP_STEPS: tuple[SetupStep, ...] = (
    _step(
        "token",
        ("Turn on the Flex Web Service and get a token", "启用 Flex Web Service 并获取 token"),
        ("Log in to the IBKR portal and open Performance & Reports > Flex Queries (or Menu > "
         "Reporting > Flex Queries).",
         "登录 IBKR 网页端，打开 Performance & Reports > Flex Queries（或 菜单 > Reporting > Flex "
         "Queries）。"),
        ("In the Flex Web Service Configuration panel, click the gear icon, turn on Flex Web "
         "Service Status and save.",
         "在 Flex Web Service Configuration 面板点齿轮图标，打开 Flex Web Service Status 并保存。"),
        ("Click Generate A New Token. Set Should Expire After to 1 year and leave Valid For IP "
         "Address empty (home IP addresses change, and a mismatch gives error 1013).",
         "点击 Generate A New Token。Should Expire After 选 1 年，Valid For IP Address 留"
         "空（家庭网络"
         "的 IP 会变，不一致时会出现错误 1013）。"),
        ("Copy the token (a long string of digits) into Settings > Broker. Note its expiry "
         "date: IBKR has no way to tell the app, and an expired token gives error 1012.",
         "把 token（一长串数字）复制到「设置 > 券商」。记下它的到期日：IBKR 不会把到期日"
         "告诉本应用，"
         "过期后会出现错误 1012。"),
        ("Generating another token later replaces this one. If another program uses Flex with "
         "the same IBKR user, it must use the same token.",
         "以后再生成新 token 会使这个失效。若其他程序也用同一 IBKR 用户访问 Flex，必须共用同一个 "
         "token。"),
    ),
    _step(
        "query",
        ("Create an Activity Flex Query", "新建 Activity Flex Query"),
        ("In the Activity Flex Query panel, click + and name the query, e.g. "
         "portfolio-reviewer. Do not use the Trade Confirmation Flex Query panel.",
         "在 Activity Flex Query 面板点 +，给查询命名，例如 portfolio-reviewer。不要使用 Trade "
         "Confirmation Flex Query 面板。"),
        ("If you have several accounts, create one query per account.",
         "如果有多个账户，请为每个账户各建一个查询。"),
    ),
    _step(
        "account_information",
        ("Sections: Account Information (non-personal fields only)",
         "部分：Account Information（只勾选非个人信息字段）"),
        ("Click Account Information and tick only: Account ID, Currency, Account Type, "
         "Customer Type, Account Capabilities, IB Entity, Date Opened, Date Funded.",
         "点击 Account Information，只勾选：Account ID、Currency、Account Type、Customer Type、"
         "Account Capabilities、IB Entity、Date Opened、Date Funded。"),
        ("Leave unticked: Name, every address field, Email, Date of Birth and anything about "
         "beneficiaries. The app does not need them and never reads them.",
         "不要勾选：姓名、所有地址字段、Email、出生日期以及任何受益人信息。本应用不需要这些信息，也"
         "不会读取。"),
    ),
    _step(
        "sections",
        ("Sections: tick these with all fields (Select All)", "部分：勾选以下各项并选择全"
        "部字段（Select All）"),
        ("Net Asset Value (NAV) in Base.", "Net Asset Value (NAV) in Base。"),
        ("Change in NAV, with Mode set to Realized & Unrealized.",
         "Change in NAV，Mode 选 Realized & Unrealized。"),
        ("Cash Report, with the options Currency Breakout and Base Currency Summary.",
         "Cash Report，选项选 Currency Breakout 和 Base Currency Summary。"),
        ("Open Positions, with Options Summary and Lot.", "Open Positions，Options 选 Su"
        "mmary 和 Lot。"),
        ("Trades, with Options Executions, Closed Lots and Wash Sales.",
         "Trades，Options 选 Executions、Closed Lots 和 Wash Sales。"),
        ("Options, Exercises, Assignments and Expirations.", "Options, Exercises, Assign"
        "ments and Expirations。"),
        ("Cash Transactions, with Options Detail and every type (dividends, payment in lieu, "
         "withholding tax, interest, fees, deposits and withdrawals).",
         "Cash Transactions，Options 选 Detail，并勾选全部类型（股息、替代股息、预扣税、"
         "利息、费用、"
         "出入金）。"),
        ("Open Dividend Accruals and Change in Dividend Accruals.",
         "Open Dividend Accruals 和 Change in Dividend Accruals。"),
        ("Financial Instrument Information.", "Financial Instrument Information。"),
        ("Currency Conversion Rate.", "Currency Conversion Rate。"),
        ("Recommended: Corporate Actions and Transfers.", "建议同时勾选：Corporate Actio"
        "ns 和 Transfers。"),
    ),
    _step(
        "delivery",
        ("Delivery Configuration", "Delivery Configuration（交付设置）"),
        ("Accounts: your one account. Format: XML. Period: Last Business Day (the app asks for "
         "its own dates anyway).",
         "Accounts：选你的一个账户。Format：XML。Period：Last Business Day（本应用会自行"
         "指定日期）。"),
    ),
    _step(
        "general",
        ("General Configuration", "General Configuration（通用设置）"),
        ("Date Format: yyyyMMdd (yyyy-MM-dd also works).", "Date Format：yyyyMMdd（yyyy-"
        "MM-dd 也可以）。"),
        ("Time Format: HH:mm:ss TimeZone (HHmmss TimeZone also works).",
         "Time Format：HH:mm:ss TimeZone（HHmmss TimeZone 也可以）。"),
        ("Date/Time Separator: ; (semicolon).", "Date/Time Separator：;（分号）。"),
        ("Profit and Loss: Default. Include Canceled Trades: No. Include Audit Trail Fields: "
         "No.",
         "Profit and Loss：Default。Include Canceled Trades：No。Include Audit Trail Fields：No。"),
        ("Display Account Alias in Place of Account ID: No. Breakout by Day: No.",
         "Display Account Alias in Place of Account ID：No。Breakout by Day：No。"),
    ),
    _step(
        "query_id",
        ("Save and copy the Query ID", "保存并复制 Query ID"),
        ("Click Continue, then Create. Back on the Flex Queries page, click the info (i) icon "
         "next to the query and copy the Query ID into Settings > Broker.",
         "点击 Continue，再点 Create。回到 Flex Queries 页面，点查询旁的 (i) 图标，把 Qu"
         "ery ID 复制到"
         "「设置 > 券商」。"),
    ),
    _step(
        "notes",
        ("Good to know", "注意事项"),
        ("IBKR prepares activity statements once a day, after the close; they are usually "
         "ready after midnight US Eastern time.",
         "IBKR 每天收盘后生成一次 Activity 对账单，通常在美东时间午夜后就绪。"),
        ("Do not press Sync holdings repeatedly with a wrong token: IBKR locks out the whole "
         "IP address for hours after repeated failures (error 1025). The app stops by itself. "
         "After a rejected token or Query ID it makes no further request until you change "
         "them or clear the block on this page; after error 1017 or an unknown error it "
         "pauses for one hour; after error 1025 it pauses for six hours.",
         "token 填错时不要反复点「同步持仓」：多次失败后 IBKR 会把整个 IP 封锁数小时（错误 "
         "1025）。本应用会自动停止：token 或 Query ID 被拒后，在你修改设置或在本页解除阻止"
         "之前不再发送请求；遇到错误 1017 或未知错误时暂停一小时；遇到错误 1025 时暂停六"
         "小时。"),
        ("Without the Flex Web Service you can download the statement by hand: run the query "
         "in the portal with Format XML and import the file.",
         "不使用 Flex Web Service 时，也可以手动下载：在网页端以 XML 格式运行该查询，再导入文件。"),
    ),
)  # fmt: skip


def flex_setup_steps(lang: str = "en") -> list[tuple[str, list[str]]]:
    """The setup steps rendered in ``lang``: ``[(title, [item, ...]), ...]``."""
    return [step.render(lang) for step in FLEX_SETUP_STEPS]


# ---------------------------------------------------------------------------
# Persisted lockout guard
# ---------------------------------------------------------------------------


class FlexGuardState(Model):
    """What the guard remembers between runs.

    ``lockout_until``: IP-wide pause after error 1025, whatever the settings.
    ``blocked_*``: pause after a rejected request; it applies only while the
    settings fingerprint is unchanged, and lasts until ``blocked_until`` or, when
    that is ``None``, until the settings change or ``FlexGuard.clear`` is called.
    """

    lockout_until: datetime | None = None
    blocked_code: int | None = None
    blocked_fingerprint: str | None = None
    blocked_until: datetime | None = None
    blocked_message: str = ""  # IBKR's error text, for the setup page


def settings_fingerprint(token: str, query_id: str) -> str:
    """A short hash that changes when the token or Query ID changes. Not reversible
    into the token, so it is safe to keep on disk."""
    return hashlib.sha256(f"{token}\0{query_id}".encode()).hexdigest()[:16]


class FlexGuard:
    """Refuses Flex calls after failures that count toward IBKR's IP lockout.

    ``path=None`` keeps the state in memory (tests, one-off use). With a path the
    state survives restarts, so a scheduled sync and the setup page's test button
    share one budget. The file holds no secret."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._memory = FlexGuardState()

    def load(self) -> FlexGuardState:
        if self.path is None:
            return self._memory.model_copy()
        if not self.path.exists():
            return FlexGuardState()
        try:
            return FlexGuardState.model_validate_json(self.path.read_text("utf-8"))
        except (OSError, ValueError, ValidationError) as exc:
            # A damaged guard file must not lock the user out forever; it is
            # replaced by the next write. Logged so the loss is visible.
            log.warning("ignoring unreadable Flex guard file %s: %s", self.path, type(exc).__name__)
            return FlexGuardState()

    def save(self, state: FlexGuardState) -> None:
        if self.path is None:
            self._memory = state.model_copy()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(state.model_dump_json())

    def clear(self, *, include_lockout: bool = False) -> None:
        """Allow a new attempt (the user says they fixed the settings). The IP-wide
        1025 pause is kept unless ``include_lockout``."""
        state = self.load()
        keep = state.lockout_until if not include_lockout else None
        self.save(FlexGuardState(lockout_until=keep))

    def active_block(self, fingerprint: str, now: datetime) -> FlexGuardState | None:
        """The state if it currently forbids a call with these settings, else None.
        Expired or superseded blocks are dropped."""
        state = self.load()
        changed = False
        if state.lockout_until and now >= state.lockout_until:
            state.lockout_until = None
            changed = True
        if state.blocked_code is not None:
            expired = state.blocked_until is not None and now >= state.blocked_until
            if expired or state.blocked_fingerprint != fingerprint:
                state = FlexGuardState(lockout_until=state.lockout_until)
                changed = True
        if changed:
            self.save(state)
        if state.lockout_until or state.blocked_code is not None:
            return state
        return None

    def record(self, code: int, fingerprint: str, now: datetime, message: str = "") -> None:
        state = self.load()
        if code in LOCKOUT_CODES:
            state.lockout_until = now + LOCKOUT_COOLDOWN
            return self.save(state)
        until = None if code in CONFIG_CODES else now + PROTOCOL_COOLDOWN
        state.blocked_code = code
        state.blocked_fingerprint = fingerprint
        state.blocked_until = until
        state.blocked_message = message
        self.save(state)

    def record_success(self) -> None:
        state = self.load()
        if state.blocked_code is not None:
            self.save(FlexGuardState(lockout_until=state.lockout_until))


# ---------------------------------------------------------------------------
# XML loading and status responses
# ---------------------------------------------------------------------------


def _load_xml(body: bytes | str, lang: str, *, from_file: bool = False) -> Element:
    """Parse ``body`` safely, turning every non-statement answer into a FlexError.

    ``from_file``: the body is a file the user picked, not an answer from IBKR,
    so a web page means the wrong file rather than a service outage."""
    data = body.encode("utf-8") if isinstance(body, str) else body
    head = data.lstrip(b"\xef\xbb\xbf \t\r\n")[:512]
    if not head:
        raise FlexError("empty", lang=lang)
    if head.startswith((b"%PDF", b"PK\x03\x04", b"\x1f\x8b")) or b"\x00" in head:
        # PDF, spreadsheet (zip), gzip or UTF-16 text: not something IBKR's
        # Flex XML ever is, and not CSV either.
        raise FlexError("not_statement_file", lang=lang)
    if not head.startswith(b"<"):
        raise FlexError("not_xml_csv", lang=lang)
    low = head.lower()
    if low.startswith(b"<!doctype html") or b"<html" in low[:256]:
        raise FlexError("html_file" if from_file else "html", lang=lang)
    try:
        return DET.fromstring(data, forbid_dtd=True)
    except DefusedXmlException as exc:
        raise FlexError("unsafe_xml", lang=lang, detail=type(exc).__name__) from exc
    except ParseError as exc:
        raise FlexError("not_xml", lang=lang, detail=str(exc), reason=str(exc)) from exc


@dataclass
class _Status:
    status: str = ""
    code: int | None = None
    message: str = ""
    reference: str = ""
    legacy_text: str = ""  # v2-style <code> text


def _child_text(el: Element, name: str) -> str:
    want = name.lower()
    for child in el:
        if child.tag.lower() == want:
            return (child.text or "").strip()
    return ""


def _parse_status(root: Element) -> _Status:
    code_text = _child_text(root, "ErrorCode")
    code: int | None = None
    if code_text:
        try:
            code = int(code_text)
        except ValueError:
            code = None
    status = _Status(
        status=_child_text(root, "Status"),
        code=code,
        message=_child_text(root, "ErrorMessage"),
        reference=_child_text(root, "ReferenceCode"),
    )
    if not status.status and code is None:
        status.legacy_text = _child_text(root, "code")
    return status


# ---------------------------------------------------------------------------
# Web-service client
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(UTC)


def last_business_day(today: date) -> date:
    """The weekday before ``today`` (exchange holidays are not known here)."""
    d = today - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


class FlexClient:
    """SendRequest, then poll GetStatement, within IBKR's rate budget.

    Nothing is sent until ``fetch_xml`` is called; the token and Query ID are
    validated first. ``sleep`` is used for the waits between polls (tests pass a
    recorder); ``now`` supplies UTC time for the guard."""

    def __init__(
        self,
        http: Http,
        token: str,
        query_id: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        guard: FlexGuard | None = None,
        lang: str = "en",
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = _utcnow,
        max_polls: int = 10,
        first_poll_delay_s: float = 5.0,
        max_send_attempts: int = 3,
    ):
        self._http = http
        self._token = (token or "").strip()
        self._query_id = (query_id or "").strip()
        self._base_url = base_url.rstrip("/")
        self.guard = guard or FlexGuard()
        self.lang = lang
        self._sleep = sleep
        self._now = now
        if max_polls < 1 or max_send_attempts < 1:
            raise ValueError("max_polls and max_send_attempts must be at least 1")
        self.max_polls = max_polls
        self.first_poll_delay_s = first_poll_delay_s
        self.max_send_attempts = max_send_attempts
        if self._token:
            http.add_secret(self._token)
        host = urlsplit(self._base_url).hostname
        if host:
            http.set_policy(host, FLEX_HOST_POLICY)

    @property
    def fingerprint(self) -> str:
        return settings_fingerprint(self._token, self._query_id)

    def guard_state(self) -> FlexGuardState | None:
        """The block that would stop the next call, if any (for the setup page)."""
        return self.guard.active_block(self.fingerprint, self._now())

    # -- public ----------------------------------------------------------------

    def fetch_xml(self, from_date: date, to_date: date) -> bytes:
        """Return the raw Activity Flex XML for ``from_date``..``to_date``.

        Raises ``FlexError`` (a ``BrokerError``) on every failure."""
        self._validate(from_date, to_date)
        self._check_guard()
        reference = self._send_request(from_date, to_date)
        body = self._poll(reference, from_date, to_date)
        self.guard.record_success()
        return body

    # -- steps -----------------------------------------------------------------

    def _validate(self, from_date: date, to_date: date) -> None:
        lang = self.lang
        if not self._base_url.startswith("https://"):
            raise FlexError("bad_base_url", lang=lang)
        if not self._token:
            raise FlexError("no_token", lang=lang)
        if not _TOKEN_RE.match(self._token):
            raise FlexError("bad_token", lang=lang)
        if not self._query_id:
            raise FlexError("no_query", lang=lang)
        if not _QUERY_ID_RE.match(self._query_id):
            raise FlexError("bad_query", lang=lang)
        today_eastern = self._now().astimezone(EASTERN).date()
        reason_key = None
        if from_date > to_date:
            reason_key = "range_order"
        elif (to_date - from_date).days + 1 > MAX_RANGE_DAYS:
            reason_key = "range_long"
        elif to_date > today_eastern:
            reason_key = "range_future"
        if reason_key:
            raise FlexError(
                "bad_range", lang=lang, start=from_date, end=to_date, reason=MESSAGES[reason_key]
            )

    def _check_guard(self) -> None:
        state = self.guard.active_block(self.fingerprint, self._now())
        if state is None:
            return
        if state.lockout_until:
            until = f"{state.lockout_until.astimezone(UTC):%Y-%m-%d %H:%M} UTC"
            raise FlexError("blocked_lockout", lang=self.lang, code=1025, until=until)
        code = state.blocked_code or 0
        reason = {lng: self._code_reason(code, state.blocked_message, lng) for lng in ("en", "zh")}
        raise FlexError("blocked", lang=self.lang, code=code, reason=reason)

    @staticmethod
    def _code_reason(code: int, message: str, lang: str) -> str:
        key = f"code_{code}"
        if key in MESSAGES and code not in LOCKOUT_CODES:
            # Drop the generic lockout sentence; the "blocked" text says it already.
            text = _text(key, lang)
            for suffix in (_LOCKOUT_EN, _LOCKOUT_ZH):
                text = text.removesuffix(suffix)
            return text
        return _text("code_unknown", lang, code=code, message=message or "-")

    def _get(self, endpoint: str, params: dict[str, str]) -> tuple[bytes, Element]:
        url = f"{self._base_url}/{endpoint}"
        try:
            response = self._http.get(url, params=params)
        except HostPaused as exc:
            raise FlexError("host_paused", lang=self.lang, retryable=True, detail=str(exc)) from exc
        except HttpError as exc:
            # net.Http has already redacted the token from the message and URL.
            if exc.status == 403:
                raise FlexError("http_403", lang=self.lang, detail=str(exc)) from exc
            raise FlexError(
                "http_error", lang=self.lang, retryable=exc.retryable, detail=str(exc),
                reason=str(exc),
            ) from exc  # fmt: skip
        body = response.content
        return body, _load_xml(body, self.lang)

    def _send_request(self, from_date: date, to_date: date) -> str:
        params = {
            "t": self._token,
            "q": self._query_id,
            "v": "3",
            "fd": f"{from_date:%Y%m%d}",
            "td": f"{to_date:%Y%m%d}",
        }
        attempt = 0
        while True:
            attempt += 1
            _, root = self._get("SendRequest", params)
            if root.tag != "FlexStatementResponse":
                raise FlexError("wrong_root", lang=self.lang, root=root.tag)
            st = _parse_status(root)
            if st.status.lower() == "success" and st.reference:
                return st.reference
            code = self._status_code(st)
            if attempt < self.max_send_attempts:
                if code in THROTTLE_CODES:
                    self._sleep(60.0)
                    continue
                if code in TRANSIENT_CODES or code in IN_PROGRESS_CODES:
                    self._sleep(30.0 * attempt)
                    continue
            raise self._fail(code, st.message, from_date, to_date)

    def _poll(self, reference: str, from_date: date, to_date: date) -> bytes:
        params = {"t": self._token, "q": reference, "v": "3"}
        self._sleep(self.first_poll_delay_s)
        for attempt in range(1, self.max_polls + 1):
            body, root = self._get("GetStatement", params)
            if root.tag == "FlexQueryResponse":
                return body
            if root.tag != "FlexStatementResponse":
                raise FlexError("wrong_root", lang=self.lang, root=root.tag)
            st = _parse_status(root)
            code = self._status_code(st)
            waiting = code in IN_PROGRESS_CODES or code in TRANSIENT_CODES
            if not (waiting or code in THROTTLE_CODES):
                raise self._fail(code, st.message, from_date, to_date)
            if attempt < self.max_polls:
                self._sleep(60.0 if code in THROTTLE_CODES else min(5.0 * attempt, 30.0))
        raise FlexError("poll_timeout", lang=self.lang, retryable=True, polls=self.max_polls)

    def _status_code(self, st: _Status) -> int:
        if st.code is not None:
            return st.code
        if st.legacy_text:
            raise FlexError("old_format", lang=self.lang, message=st.legacy_text)
        raise FlexError("bad_status", lang=self.lang)

    def _fail(self, code: int, message: str, from_date: date, to_date: date) -> FlexError:
        """The FlexError for ``code``; codes that count toward IBKR's lockout are
        recorded in the guard first."""
        now = self._now()
        if not (
            code in NOT_READY_CODES
            or code in TRANSIENT_CODES
            or code in IN_PROGRESS_CODES
            or code in THROTTLE_CODES
        ):
            self.guard.record(code, self.fingerprint, now, message)
        return error_for_code(code, message, lang=self.lang, period=(from_date, to_date), now=now)


def error_for_code(
    code: int,
    message: str,
    *,
    lang: str = "en",
    period: tuple[date, date] | None = None,
    now: datetime | None = None,
) -> FlexError:
    """Map an IBKR Flex error code to a FlexError with fix instructions.

    ``retryable`` is True only for codes where waiting helps (data not ready,
    server busy, rate limit). It never is for configuration codes: retrying
    those counts toward IBKR's IP lockout."""
    now = now or _utcnow()
    detail = f"IBKR error {code}: {message}"
    if code in NOT_READY_CODES:
        recent = period is None or (now.astimezone(EASTERN).date() - period[1]).days <= 4
        if code == 1003 and not recent:
            assert period is not None
            return FlexError(
                "unavailable", lang=lang, code=code, detail=detail, start=period[0], end=period[1]
            )
        return FlexError(
            "not_ready", lang=lang, retryable=True, code=code, detail=detail, message=message
        )
    if code in TRANSIENT_CODES or code in IN_PROGRESS_CODES:
        return FlexError("transient", lang=lang, retryable=True, code=code, detail=detail)
    if code in THROTTLE_CODES:
        return FlexError("throttled", lang=lang, retryable=True, code=code, detail=detail)
    if code in LOCKOUT_CODES:
        until = f"{(now + LOCKOUT_COOLDOWN).astimezone(UTC):%Y-%m-%d %H:%M} UTC"
        return FlexError("code_1025", lang=lang, code=code, detail=detail, until=until)
    key = f"code_{code}"
    if key in MESSAGES:
        return FlexError(key, lang=lang, code=code, detail=detail)
    return FlexError("code_unknown", lang=lang, code=code, detail=detail, message=message or "-")


# ---------------------------------------------------------------------------
# Statement parser
# ---------------------------------------------------------------------------


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


_INSTRUMENT_ATTRS = _names(
    "accountId acctAlias model currency fxRateToBase assetCategory subCategory symbol "
    "description conid securityID securityIDType cusip isin figi listingExchange "
    "underlyingConid underlyingSymbol underlyingSecurityID underlyingListingExchange issuer "
    "issuerCountryCode multiplier strike expiry putCall principalAdjustFactor serialNumber "
    "deliveryType commodityType fineness weight"
)
_KNOWN_ATTRS: dict[str, frozenset[str]] = {
    "OpenPosition": _INSTRUMENT_ATTRS
    | _names(
        "reportDate position markPrice positionValue positionValueInBase openPrice "
        "costBasisPrice costBasisMoney percentOfNAV fifoPnlUnrealized side levelOfDetail "
        "openDateTime holdingPeriodDateTime vestingDate code originatingOrderID "
        "originatingTransactionID accruedInt unrealizedCapitalGainsPnl unrealizedFxPnl"
    ),
    "Trade": _INSTRUMENT_ATTRS
    | _names(
        "tradeID transactionID ibExecID ibOrderID reportDate tradeDate tradeTime dateTime "
        "settleDateTarget transactionType exchange buySell quantity tradePrice tradeMoney "
        "proceeds taxes ibCommission ibCommissionCurrency netCash netCashInBase closePrice "
        "openCloseIndicator notes cost fifoPnlRealized capitalGainsPnl fxPnl mtmPnl orderType "
        "orderTime openDateTime holdingPeriodDateTime whenRealized whenReopened origTradeID "
        "origTradeDate origTradePrice origOrderID origTransactionID relatedTradeID "
        "relatedTransactionID isAPIOrder brokerageOrderID orderReference volatilityOrderLink "
        "exchOrderId extExecID clearingFirmID traderID levelOfDetail changeInPrice "
        "changeInQuantity accruedInt positionActionID rtn initialInvestment rfqID"
    ),
    "CashTransaction": _INSTRUMENT_ATTRS
    | _names(
        "dateTime settleDate reportDate exDate amount type tradeID code transactionID "
        "clientReference actionID levelOfDetail availableForTradingDate"
    ),
    "OpenDividendAccrual": _INSTRUMENT_ATTRS
    | _names(
        "exDate payDate quantity grossRate grossAmount tax fee netAmount code fromAcct toAcct "
        "reportDate actionID"
    ),
    "SecurityInfo": _INSTRUMENT_ATTRS
    | _names("underlyingCategory type maturity issueDate code settlementPolicyMethod"),
    "ConversionRate": _names("reportDate fromCurrency toCurrency rate"),
    "AccountInformation": _names(
        "accountId acctAlias model currency name firstName lastName accountType customerType "
        "accountCapabilities tradingPermissions registeredRepName registeredRepPhone "
        "dateOpened dateFunded dateClosed lastTradedDate street street2 city state country "
        "postalCode streetResidentialAddress street2ResidentialAddress cityResidentialAddress "
        "stateResidentialAddress countryResidentialAddress postalCodeResidentialAddress "
        "masterName ibEntity primaryEmail dateOfBirth"
    ),
}
_NAV_BASES = _names(
    "cash stock options bonds commodities funds notes crypto interestAccruals dividendAccruals "
    "softDollars brokerCashComponent brokerInterestAccrualsComponent brokerFeesAccrualsComponent "
    "marginFinancingChargeAccruals forexCfdUnrealizedPl cfdUnrealizedPl ipoSubscription "
    "physDel slbCashCollateral slbDirectSecuritiesBorrowed slbDirectSecuritiesLent "
    "insuredBankDepositRedemptionCashComponent total"
)
_KNOWN_ATTRS["EquitySummaryByReportDateInBase"] = _names(
    "accountId acctAlias model currency reportDate"
) | frozenset(f"{b}{s}" for b in _NAV_BASES for s in ("", "Long", "Short"))
_KNOWN_ATTRS["ChangeInNAV"] = _names(
    "accountId acctAlias model currency fromDate toDate startingValue mtm realized "
    "changeInUnrealized costAdjustments transferredPnlAdjustments depositsWithdrawals "
    "internalCashTransfers assetTransfers debitCardActivity billPay dividends withholdingTax "
    "withholding871m withholdingTaxCollected changeInDividendAccruals interest "
    "changeInInterestAccruals advisorFees brokerFees changeInBrokerFeeAccruals clientFees "
    "otherFees feesReceivables commissions commissionReceivables forexCommissions "
    "transactionTax taxReceivables salesTax softDollars netFxTrading fxTranslation "
    "corporateActionProceeds linkingAdjustments other endingValue twr grantActivity "
    "excessFundSweep billableSalesTax paxosTransfers referralFee"
)
_CASH_REPORT_BASES = _names(
    "startingCash commissions depositWithdrawals deposits withdrawals dividends brokerInterest "
    "bondInterest netTradesSales netTradesPurchases otherFees paymentInLieu withholdingTax "
    "withholding871m fxTranslationGainLoss endingCash endingSettledCash debitCardActivity "
    "billPay commissionCreditsRedemption brokerFees advisorFees clientFees otherIncome "
    "transactionTax salesTax accountTransfers internalTransfers linkingAdjustments "
    "cashSettlingMtm realizedVm realizedForexVm other excessFundSweep netTradesPurchasesPaxos "
    "slbNetCash slbStartingCashCollateral slbEndingCashCollateral slbNetCashCollateral "
    "slbNetSettledCashCollateral slbStartingSettledCashCollateral slbEndingSettledCashCollateral "
    "billableSalesTax referralFee incentiveCouponAccrual interestAccruals withholdingCollectedTax "
    "carbonCredits changeInBrokerFeeAccruals"
)
_CASH_REPORT_RE = re.compile(r"^(?P<base>[A-Za-z0-9]+?)(?:Sec|Com|Paxos)?(?:MTD|YTD)?$")
_CASH_REPORT_FIXED = _names("accountId acctAlias model currency fromDate toDate levelOfDetail")

# Sections: the ones read, and the ones IBKR may send that are skipped on purpose.
_READ_SECTIONS = _names(
    "AccountInformation ChangeInNAV EquitySummaryInBase CashReport OpenPositions Trades "
    "CashTransactions OpenDividendAccruals SecuritiesInfo ConversionRates"
)
_SKIPPED_SECTIONS = _names(
    "OptionEAE ChangeInDividendAccruals CorporateActions Transfers PriorPeriodPositions "
    "InterestAccruals MTMPerformanceSummaryInBase FIFOPerformanceSummaryInBase "
    "MTDYTDPerformanceSummary StmtFunds ChangeInPositionValues NetStockPositionSummary "
    "ComplexPositions FxPositions TradeTransfers TransactionTaxes UnbundledCommissionDetails "
    "SLBActivities SLBFees SLBOpenContracts ClientFees ClientFeesDetail DebitCardActivities "
    "SoftDollars HardToBorrowDetails SalesTaxes FxTransactions UnsettledTransfers "
    "PendingExcercises PendingExercises FdicInsuredDepositsByBank IncentiveCouponAccrualDetails "
    "RoutingCommissions TierInterestDetails CommissionCredits CFDCharges "
    "MutualFundDividendDetails FxClosedLots InterestDetails ChangeInNAVInBase "
    "EquitySummaryByReportDateInBase NetStockPosition SecuritiesBorrowed SecuritiesLent "
    "ModelPerformanceSummaryInBase ModelInformation ConsolidatedEquitySummaryInBase "
    "BondInterestReceivedDetails CashTransactionsSummary"
)
_ROW_TAGS = {
    "EquitySummaryInBase": {"EquitySummaryByReportDateInBase"},
    "CashReport": {"CashReportCurrency"},
    "OpenPositions": {"OpenPosition"},
    "Trades": {"Trade", "Lot", "Order", "SymbolSummary", "AssetSummary", "WashSale"},
    "CashTransactions": {"CashTransaction"},
    "OpenDividendAccruals": {"OpenDividendAccrual"},
    "SecuritiesInfo": {"SecurityInfo"},
    "ConversionRates": {"ConversionRate"},
}

_ASSET_CLASSES: dict[str, AssetClass] = {
    "STK": AssetClass.STOCK,
    "OPT": AssetClass.OPTION,
    "FOP": AssetClass.OPTION,
    "FUT": AssetClass.FUTURE,
    "BOND": AssetClass.BOND,
    "BILL": AssetClass.BOND,
    "FUND": AssetClass.FUND,
    "CRYPTO": AssetClass.CRYPTO,
    "CASH": AssetClass.CASH,
    "WAR": AssetClass.OTHER,
    "IOPT": AssetClass.OTHER,
    "CMDTY": AssetClass.OTHER,
    "CFD": AssetClass.OTHER,
}
_CASH_TYPES: dict[str, CashTransactionType] = {
    "dividends": CashTransactionType.DIVIDEND,
    "dividend": CashTransactionType.DIVIDEND,
    "paymentinlieuofdividends": CashTransactionType.PAYMENT_IN_LIEU,
    "paymentinlieu": CashTransactionType.PAYMENT_IN_LIEU,
    "withholdingtax": CashTransactionType.WITHHOLDING_TAX,
    "whtax": CashTransactionType.WITHHOLDING_TAX,
    "871mwithholding": CashTransactionType.WITHHOLDING_TAX,
    "withholding871m": CashTransactionType.WITHHOLDING_TAX,
    "brokerinterestreceived": CashTransactionType.INTEREST,
    "brokerinterestpaid": CashTransactionType.INTEREST,
    "bondinterestreceived": CashTransactionType.INTEREST,
    "bondinterestpaid": CashTransactionType.INTEREST,
    "brokerintrcvd": CashTransactionType.INTEREST,
    "brokerintpaid": CashTransactionType.INTEREST,
    "bondintrcvd": CashTransactionType.INTEREST,
    "bondintpaid": CashTransactionType.INTEREST,
    "otherfees": CashTransactionType.FEE,
    "fees": CashTransactionType.FEE,
    "advisorfees": CashTransactionType.FEE,
    "commissionadjustments": CashTransactionType.FEE,
    "commadj": CashTransactionType.FEE,
    "depositswithdrawals": CashTransactionType.DEPOSIT_WITHDRAWAL,
    "depositwithdraw": CashTransactionType.DEPOSIT_WITHDRAWAL,
}
_PERSONAL_ATTRS = _names(
    "name firstName lastName street street2 city state country postalCode primaryEmail "
    "dateOfBirth streetResidentialAddress street2ResidentialAddress cityResidentialAddress "
    "stateResidentialAddress countryResidentialAddress postalCodeResidentialAddress masterName"
)  # never read; listed so that the code that reads attributes can assert it


class _BadDate(ValueError):
    pass


@dataclass
class _Ctx:
    lang: str
    default_tz: ZoneInfo
    base: str = "USD"
    warnings: dict[str, None] = field(default_factory=dict)
    unknown_attrs: dict[str, set[str]] = field(default_factory=dict)
    unknown_sections: set[str] = field(default_factory=set)

    def warn(self, message_key: str, /, **params: object) -> None:
        self.warnings[_text(message_key, self.lang, **params)] = None

    def check_attrs(self, el: Element, tag: str | None = None) -> None:
        tag = tag or el.tag
        if tag == "CashReportCurrency":
            for name in el.attrib:
                if name in _CASH_REPORT_FIXED:
                    continue
                m = _CASH_REPORT_RE.match(name)
                if not (
                    m and (m.group("base") in _CASH_REPORT_BASES or name in _CASH_REPORT_BASES)
                ):
                    self.unknown_attrs.setdefault(tag, set()).add(name)
            return
        known = _KNOWN_ATTRS.get(tag)
        if known is None:
            return
        extra = set(el.attrib) - known
        if extra:
            self.unknown_attrs.setdefault(tag, set()).update(extra)

    def finish(self) -> list[str]:
        if self.unknown_sections:
            self.warn("w.unknown_section", names=", ".join(sorted(self.unknown_sections)))
        if self.unknown_attrs:
            items = sorted(f"{tag}@{a}" for tag, names in self.unknown_attrs.items() for a in names)
            shown = ", ".join(items[:20]) + (f" (+{len(items) - 20})" if len(items) > 20 else "")
            self.warn("w.unknown_attrs", names=shown)
        return list(self.warnings)


def _s(attrs: dict[str, str], name: str) -> str:
    assert name not in _PERSONAL_ATTRS, name
    return (attrs.get(name) or "").strip()


def _num(attrs: dict[str, str], name: str, ctx: _Ctx, element: str) -> float | None:
    raw = _s(attrs, name)
    if raw == "" or raw.upper() in ("MULTI", "N/A", "--"):
        return None
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        ctx.warn("w.bad_value", value=raw, element=element, field=name)
        return None
    if not value.is_finite():
        ctx.warn("w.bad_value", value=raw, element=element, field=name)
        return None
    result = float(value)
    if not math.isfinite(result):  # too large for a float
        ctx.warn("w.bad_value", value=raw, element=element, field=name)
        return None
    return result


def _parse_date(raw: str) -> date | None:
    raw = raw.strip()
    if raw == "" or raw.upper() == "MULTI":
        return None
    if _DATE8.match(raw):
        return datetime.strptime(raw, "%Y%m%d").date()
    if _DATE10.match(raw):
        return date.fromisoformat(raw)
    m = _DATETIME_RE.match(raw)
    if m:
        return _parse_date(m.group("date"))
    raise _BadDate(raw)


def _tzinfo(abbrev: str | None, ctx: _Ctx) -> timezone | ZoneInfo:
    if not abbrev:
        return ctx.default_tz
    if abbrev[0] in "+-":
        digits = abbrev[1:].replace(":", "")
        delta = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        return timezone(delta if abbrev[0] == "+" else -delta)
    offset = _TZ_OFFSETS.get(abbrev.upper())
    if offset is None:
        ctx.warn("w.tz_unknown", tz=abbrev)
        return ctx.default_tz
    return timezone(timedelta(hours=offset))


def _parse_datetime(raw: str, ctx: _Ctx) -> tuple[date, datetime] | None:
    """``(local date, datetime)``: aware UTC when a time is given, naive midnight
    when only a date is. ``None`` for empty/MULTI; ``_BadDate`` when unreadable."""
    raw = raw.strip()
    if raw == "" or raw.upper() == "MULTI":
        return None
    m = _DATETIME_RE.match(raw)
    if not m:
        raise _BadDate(raw)
    d = _parse_date(m.group("date"))
    assert d is not None
    t = m.group("time")
    if not t:
        return d, datetime(d.year, d.month, d.day)
    t = t.replace(":", "")
    local = datetime(d.year, d.month, d.day, int(t[:2]), int(t[2:4]), int(t[4:6]))
    try:
        aware = local.replace(tzinfo=_tzinfo(m.group("tz"), ctx))
    except ValueError as exc:
        raise _BadDate(raw) from exc
    return d, aware.astimezone(UTC)


def _date_attr(attrs: dict[str, str], name: str, ctx: _Ctx, element: str) -> date | None:
    try:
        return _parse_date(_s(attrs, name))
    except (_BadDate, ValueError):
        ctx.warn("w.bad_value", value=_s(attrs, name), element=element, field=name)
        return None


def _datetime_attr(
    attrs: dict[str, str], name: str, ctx: _Ctx, element: str
) -> tuple[date, datetime] | None:
    try:
        return _parse_datetime(_s(attrs, name), ctx)
    except (_BadDate, ValueError):
        ctx.warn("w.bad_value", value=_s(attrs, name), element=element, field=name)
        return None


def _check_statement_date(value: str, field_name: str, lang: str, *, with_time: bool) -> None:
    """Refuse the statement when a header date is in a format we would have to guess."""
    if value == "":
        return
    ok = (
        bool(_DATETIME_RE.match(value))
        if with_time
        else bool(_DATE8.match(value) or _DATE10.match(value))
    )
    if ok:
        try:
            _parse_date(value)
            return
        except (_BadDate, ValueError):
            pass
    raise FlexError("date_format", lang=lang, value=value, field=field_name)


@dataclass
class _Rates:
    """Conversion rates to base, by currency and date."""

    base: str
    by_ccy: dict[str, dict[date, float]] = field(default_factory=dict)

    def add(self, ccy: str, d: date | None, rate: float) -> None:
        if ccy and rate > 0:
            self.by_ccy.setdefault(ccy.upper(), {})[d or date.min] = rate

    def get(self, ccy: str, on: date) -> float | None:
        ccy = ccy.upper()
        if ccy == self.base:
            return 1.0
        rates = self.by_ccy.get(ccy)
        if not rates:
            return None
        if on in rates:
            return rates[on]
        earlier = [d for d in rates if d <= on]
        return rates[max(earlier)] if earlier else rates[min(rates)]


def _merged(attrs: dict[str, str], secinfo: dict[str, dict[str, str]]) -> dict[str, str]:
    """Row attributes, with blanks filled from Financial Instrument Information."""
    info = secinfo.get(_s(attrs, "conid"))
    if not info:
        return attrs
    merged = dict(info)
    merged.update({k: v for k, v in attrs.items() if (v or "").strip()})
    return merged


def _instrument(
    attrs: dict[str, str], ctx: _Ctx, element: str, secinfo: dict[str, dict[str, str]]
) -> Instrument | None:
    a = _merged(attrs, secinfo)
    symbol = _s(a, "symbol").upper()
    if not symbol:
        return None
    category = _s(a, "assetCategory").upper()
    asset_class = _ASSET_CLASSES.get(category)
    if asset_class is None:
        ctx.warn(
            "w.unknown_value", value=category, element=element, field="assetCategory",
            fallback="other",
        )  # fmt: skip
        asset_class = AssetClass.OTHER
    if asset_class is AssetClass.STOCK and _s(a, "subCategory").upper() == "ETF":
        asset_class = AssetClass.ETF
    conid_raw = _s(a, "conid")
    conid = int(conid_raw) if conid_raw.isdigit() else None
    multiplier = _num(a, "multiplier", ctx, element)
    if not multiplier or multiplier <= 0:
        multiplier = 1.0
    isin = _s(a, "isin") or (_s(a, "securityID") if _s(a, "securityIDType") == "ISIN" else "")
    cusip = _s(a, "cusip") or (_s(a, "securityID") if _s(a, "securityIDType") == "CUSIP" else "")
    right = None
    expiry = strike = None
    underlying = _s(a, "underlyingSymbol").upper() or None
    if asset_class in (AssetClass.OPTION, AssetClass.FUTURE, AssetClass.OTHER):
        expiry = _date_attr(a, "expiry", ctx, element)
        strike = _num(a, "strike", ctx, element)
    if asset_class is AssetClass.OPTION:
        if underlying is None:
            # Without Underlying Symbol, Instrument.key would repeat the whole OCC
            # symbol. Its root is the underlying, so use it and say so.
            occ = _OCC_SYMBOL_RE.match(symbol)
            if occ:
                underlying = occ.group("root")
                ctx.warn("w.no_underlying", element=element)
        pc = _s(a, "putCall").upper()
        if pc in ("P", "PUT"):
            right = OptionRight.PUT
        elif pc in ("C", "CALL"):
            right = OptionRight.CALL
        elif pc:
            ctx.warn("w.unknown_value", value=pc, element=element, field="putCall", fallback="-")
    return Instrument(
        symbol=symbol,
        asset_class=asset_class,
        currency=(_s(a, "currency") or ctx.base).upper(),
        name=_s(a, "description") or None,
        exchange=_s(a, "listingExchange") or None,
        multiplier=multiplier,
        conid=conid,
        isin=isin or None,
        cusip=cusip or None,
        underlying_symbol=underlying,
        expiry=expiry,
        strike=strike,
        right=right,
    )


def _fx(attrs: dict[str, str], ctx: _Ctx, element: str, rates: _Rates, on: date, ccy: str,
        what: str) -> float:  # fmt: skip
    fx = _num(attrs, "fxRateToBase", ctx, element)
    if fx and fx > 0:
        return fx
    rate = rates.get(ccy, on)
    if rate is not None:
        return rate
    ctx.warn("w.no_fx_rate", what=what, currency=ccy, base=ctx.base)
    return 1.0


_IRA_RE = re.compile(r"\bira\b", re.IGNORECASE)


def flex_account_profile(info: Mapping[str, str]) -> dict[str, str | bool | None]:
    """What kind of account an ``AccountInformation`` row describes.

    The keys match the housekeeping ``AccountProfile``: ``capability`` is
    ``"cash"`` or ``"margin"`` (from ``accountCapabilities``, e.g. "Cash",
    "Margin", "Reg T Margin", "Portfolio Margin"); ``is_ira`` is true when
    ``customerType`` or ``accountType`` names an IRA (e.g. "IRA Roth New");
    ``ib_entity`` and ``customer_type`` are IBKR's own wording. ``None`` means
    the query did not include the field or IBKR used a value not listed here."""

    def text(name: str) -> str | None:
        return (info.get(name) or "").strip() or None

    capabilities = (text("accountCapabilities") or "").lower()
    capability: str | None = None
    if "margin" in capabilities:
        capability = "margin"
    elif "cash" in capabilities:
        capability = "cash"
    kinds = [v for v in (text("customerType"), text("accountType")) if v]
    is_ira = any(_IRA_RE.search(v) for v in kinds) if kinds else None
    return {
        "capability": capability,
        "is_ira": is_ira,
        "ib_entity": text("ibEntity"),
        "customer_type": text("customerType"),
    }


def _stable_id(*parts: object) -> str:
    return "flex-" + hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def parse_flex_statements(
    xml: bytes | str,
    *,
    lang: str = "en",
    default_tz: str = "America/New_York",
    source: str = SOURCE,
    expected_period: tuple[date, date] | None = None,
) -> list[BrokerStatement]:
    """Parse an Activity Flex XML document into one ``BrokerStatement`` per account.

    Raises ``FlexError`` when the document is not a usable Activity statement
    (wrong format, ambiguous dates, account alias, Breakout by Day, missing
    sections the snapshot cannot do without)."""
    root = _load_xml(xml, lang, from_file=source == FILE_SOURCE)
    if root.tag == "FlexStatementResponse":
        # A status/error answer saved as a file, or passed in by mistake.
        st = _parse_status(root)
        if st.code is not None:
            raise error_for_code(st.code, st.message, lang=lang)
        raise FlexError("wrong_root", lang=lang, root=root.tag)
    if root.tag != "FlexQueryResponse":
        raise FlexError("wrong_root", lang=lang, root=root.tag)
    query_type = (root.get("type") or "").strip().upper()
    if query_type == "TCF":
        raise FlexError("tcf", lang=lang)

    messages: list[str] = []
    for msg in root.iter("Message"):
        text = " ".join((msg.text or "").split()) or " ".join(
            f"{k}={v}" for k, v in msg.attrib.items()
        )
        if text:
            messages.append(text)

    statements = list(root.iter("FlexStatement"))
    if not statements:
        raise FlexError("no_statements", lang=lang)
    counts: dict[str, int] = {}
    for st_el in statements:
        acct = (st_el.get("accountId") or "").strip()
        counts[acct] = counts.get(acct, 0) + 1
    for acct, count in counts.items():
        if count > 1:
            raise FlexError("breakout_by_day", lang=lang, account=acct or "-", count=count)

    results = []
    for st_el in statements:
        ctx = _Ctx(lang=lang, default_tz=ZoneInfo(default_tz))
        if query_type == "":
            ctx.warn("w.no_type")
        elif query_type != "AF":
            ctx.warn("w.unknown_value", value=query_type, element="FlexQueryResponse",
                     field="type", fallback="AF")  # fmt: skip
        for text in messages:
            ctx.warn("w.message", text=text)
        results.append(_parse_one(st_el, ctx, source, expected_period))
    return results


def parse_flex_statement(
    xml: bytes | str,
    *,
    lang: str = "en",
    account_id: str | None = None,
    default_tz: str = "America/New_York",
    source: str = SOURCE,
    expected_period: tuple[date, date] | None = None,
) -> BrokerStatement:
    """Parse an Activity Flex XML document holding one account (or pick
    ``account_id`` from several). See ``parse_flex_statements``."""
    statements = parse_flex_statements(
        xml, lang=lang, default_tz=default_tz, source=source, expected_period=expected_period
    )
    accounts = [s.snapshot.account_id for s in statements]
    if account_id:
        for s in statements:
            if s.snapshot.account_id == account_id:
                return s
        raise FlexError(
            "account_not_found", lang=lang, account=account_id, accounts=", ".join(accounts)
        )
    if len(statements) > 1:
        raise FlexError(
            "multi_account", lang=lang, count=len(statements), accounts=", ".join(accounts)
        )
    return statements[0]


def _parse_one(
    st_el: Element, ctx: _Ctx, source: str, expected_period: tuple[date, date] | None
) -> BrokerStatement:
    lang = ctx.lang
    account_id = (st_el.get("accountId") or "").strip()
    from_raw = (st_el.get("fromDate") or "").strip()
    to_raw = (st_el.get("toDate") or "").strip()
    _check_statement_date(from_raw, "FlexStatement fromDate", lang, with_time=False)
    _check_statement_date(to_raw, "FlexStatement toDate", lang, with_time=False)
    _check_statement_date(
        (st_el.get("whenGenerated") or "").strip(), "FlexStatement whenGenerated", lang,
        with_time=True,
    )  # fmt: skip
    period_start = _parse_date(from_raw) if from_raw else None
    period_end = _parse_date(to_raw) if to_raw else None
    if period_end is None:
        raise FlexError("missing_dates", lang=lang)

    # -- collect sections ----------------------------------------------------
    sections: dict[str, Element] = {}
    for child in st_el:
        tag = child.tag
        if tag in _READ_SECTIONS:
            sections.setdefault(tag, child)
        elif tag not in _SKIPPED_SECTIONS:
            ctx.unknown_sections.add(tag)

    def rows(section: str, tag: str) -> list[dict[str, str]]:
        container = sections.get(section)
        if container is None:
            return []
        out = []
        allowed = _ROW_TAGS.get(section, set())
        for el in container:
            if el.tag == tag:
                ctx.check_attrs(el)
                out.append(dict(el.attrib))
            elif el.tag not in allowed:
                ctx.unknown_sections.add(f"{section}/{el.tag}")
        return out

    info_el = sections.get("AccountInformation")
    info = dict(info_el.attrib) if info_el is not None else {}
    if info_el is not None:
        ctx.check_attrs(info_el)

    # -- account id: refuse aliases and consolidated statements ----------------
    alias = _s(info, "acctAlias")
    if not _ACCOUNT_ID_RE.match(account_id) or (alias and alias == account_id):
        raise FlexError("alias", lang=lang, value=account_id or "-")

    nav_rows = rows("EquitySummaryInBase", "EquitySummaryByReportDateInBase")
    change_el = sections.get("ChangeInNAV")
    change = dict(change_el.attrib) if change_el is not None else {}
    if change_el is not None:
        ctx.check_attrs(change_el)
        # The Mode option decides which attributes exist: ``mtm`` only in
        # Mark-to-Market mode, ``realized``/``changeInUnrealized`` only in
        # Realized & Unrealized mode (the one the setup steps ask for).
        if "mtm" in change and not ({"realized", "changeInUnrealized"} & set(change)):
            ctx.warn("w.nav_mtm_mode")

    base = (
        _s(info, "currency")
        or next((_s(r, "currency") for r in nav_rows if _s(r, "currency")), "")
        or _s(change, "currency")
    ).upper()
    if not base:
        raise FlexError("missing_base_currency", lang=lang)
    ctx.base = base

    for r in rows("OpenPositions", "OpenPosition") + rows("Trades", "Trade"):
        acct = _s(r, "accountId")
        if acct and acct != account_id:
            raise FlexError("alias", lang=lang, value=acct)

    # -- reference data ----------------------------------------------------------
    secinfo: dict[str, dict[str, str]] = {}
    for r in rows("SecuritiesInfo", "SecurityInfo"):
        conid = _s(r, "conid")
        if conid:
            secinfo.setdefault(conid, r)
    rates = _Rates(base=base)
    for r in rows("ConversionRates", "ConversionRate"):
        if _s(r, "toCurrency").upper() not in ("", base):
            continue
        rate = _num(r, "rate", ctx, "ConversionRate")
        if rate:
            rates.add(_s(r, "fromCurrency"), _date_attr(r, "reportDate", ctx, "ConversionRate"),
                      rate)  # fmt: skip

    # -- net asset value -------------------------------------------------------
    nav_row = _pick_nav_row(nav_rows, period_end, ctx)
    nav_total = _num(nav_row, "total", ctx, "EquitySummaryByReportDateInBase") if nav_row else None
    if nav_total is None:
        nav_total = _num(change, "endingValue", ctx, "ChangeInNAV") if change else None
        if nav_total is None:
            raise FlexError("missing_nav", lang=lang)
        ctx.warn("w.nav_fallback")
    nav_cash = _num(nav_row, "cash", ctx, "EquitySummaryByReportDateInBase") if nav_row else None
    accruals = 0.0
    if nav_row:
        for name in ("interestAccruals", "dividendAccruals"):
            accruals += _num(nav_row, name, ctx, "EquitySummaryByReportDateInBase") or 0.0

    # -- positions and lots --------------------------------------------------------
    if "OpenPositions" not in sections:
        held = nav_total - (nav_cash or 0.0) - accruals
        if abs(held) > 1.0:
            raise FlexError("missing_positions", lang=lang, value=f"{held:,.2f} {base}")
        ctx.warn("w.section_absent", section="Open Positions", portal="Open Positions")
    positions, lots = _positions(rows("OpenPositions", "OpenPosition"), ctx, secinfo, rates,
                                 period_end)  # fmt: skip

    # -- cash ------------------------------------------------------------------------
    cash = _cash(sections, rows, ctx, rates, period_end, nav_cash)

    # -- activity --------------------------------------------------------------------
    if "Trades" not in sections:
        ctx.warn("w.section_absent", section="Trades", portal="Trades (Executions)")
    trades = _trades(rows("Trades", "Trade"), ctx, secinfo, rates, account_id)
    if "CashTransactions" not in sections:
        ctx.warn("w.section_absent", section="Cash Transactions", portal="Cash Transactions")
    cash_txns = _cash_transactions(
        rows("CashTransactions", "CashTransaction"), ctx, secinfo, rates, account_id
    )
    if "OpenDividendAccruals" not in sections:
        ctx.warn("w.section_absent", section="Open Dividend Accruals",
                 portal="Open Dividend Accruals")  # fmt: skip
    accrual_rows = rows("OpenDividendAccruals", "OpenDividendAccrual")
    dividend_accruals = _dividend_accruals(accrual_rows, ctx, secinfo)

    # -- summary and consistency ---------------------------------------------------
    cash_base = sum(c.amount_base for c in cash)
    positions_base = sum(p.market_value_base for p in positions)
    summary_cash = nav_cash if nav_cash is not None else cash_base
    total = positions_base + summary_cash + accruals
    if abs(total - nav_total) > max(1.0, 0.001 * abs(nav_total)):
        ctx.warn(
            "w.nav_mismatch", total=f"{total:,.2f} {base}", nav=f"{nav_total:,.2f} {base}",
            diff=f"{total - nav_total:,.2f} {base}",
        )  # fmt: skip

    if expected_period and period_start and (period_start, period_end) != expected_period:
        ctx.warn(
            "w.period_mismatch", got_start=period_start, got_end=period_end,
            want_start=expected_period[0], want_end=expected_period[1],
        )  # fmt: skip

    snapshot = PortfolioSnapshot(
        account_id=account_id,
        as_of=period_end,
        base_currency=base,
        source=source,
        positions=positions,
        lots=lots,
        cash=cash,
        dividend_accruals=dividend_accruals,
        summary=AccountSummary(
            net_liquidation=nav_total,
            cash=summary_cash,
            gross_position_value=sum(abs(p.market_value_base) for p in positions),
            # Flex has no margin requirements; see the module docstring.
        ),
        # No AccountInformation section: the statement says nothing about the account.
        account=AccountTraits(**flex_account_profile(info)) if info_el is not None else None,
    )
    return BrokerStatement(
        snapshot=snapshot,
        trades=trades,
        cash_transactions=cash_txns,
        period_start=period_start,
        period_end=period_end,
        warnings=ctx.finish(),
    )


def _pick_nav_row(nav_rows: list[dict[str, str]], period_end: date, ctx: _Ctx) -> dict[str, str]:
    dated: list[tuple[date, dict[str, str]]] = []
    for r in nav_rows:
        d = _date_attr(r, "reportDate", ctx, "EquitySummaryByReportDateInBase")
        if d is not None and d <= period_end:
            dated.append((d, r))
    if not dated:
        return {}
    d, row = max(dated, key=lambda x: x[0])
    if d != period_end:
        ctx.warn("w.nav_date", got=d, want=period_end)
    return row


def _positions(
    rows: list[dict[str, str]],
    ctx: _Ctx,
    secinfo: dict[str, dict[str, str]],
    rates: _Rates,
    as_of: date,
) -> tuple[list[Position], list[Lot]]:
    element = "OpenPosition"
    summary_rows, lot_rows = [], []
    fx_rows = 0
    for r in rows:
        if _s(r, "assetCategory").upper() == "CASH":
            fx_rows += 1
            continue
        level = _s(r, "levelOfDetail").upper()
        if level in ("", "SUMMARY"):
            summary_rows.append(r)
        elif level == "LOT":
            lot_rows.append(r)
        else:
            ctx.warn("w.bad_row", element=element, what=_s(r, "symbol") or "-",
                     reason=_text("r.bad_level", ctx.lang, value=level))  # fmt: skip
    if fx_rows:
        ctx.warn("w.fx_position", count=fx_rows)

    lots: list[Lot] = []
    lot_sums: dict[str, dict[str, Any]] = {}
    for r in lot_rows:
        inst = _instrument(r, ctx, element, secinfo)
        if inst is None:
            ctx.warn("w.bad_row", element=element, what="-", reason=_text("r.no_symbol", ctx.lang))
            continue
        qty = _num(r, "position", ctx, element)
        if qty is None:
            ctx.warn("w.bad_row", element=element, what=inst.key,
                     reason=_text("r.no_quantity", ctx.lang))  # fmt: skip
            continue
        if _s(r, "side").lower() == "short" and qty > 0:
            qty = -qty
        cbm = _num(r, "costBasisMoney", ctx, element)
        cbp = _num(r, "costBasisPrice", ctx, element)
        if cbp is None and cbm is not None and qty:
            cbp = cbm / (qty * inst.multiplier)
        if cbm is None and cbp is not None:
            cbm = cbp * qty * inst.multiplier
        opened = _datetime_attr(r, "openDateTime", ctx, element) or _datetime_attr(
            r, "holdingPeriodDateTime", ctx, element
        )
        acc = lot_sums.setdefault(inst.key, {"rows": [], "inst": inst})
        acc["rows"].append(r)
        if opened is None:
            ctx.warn("w.bad_row", element=element, what=inst.key,
                     reason=_text("r.no_date", ctx.lang))  # fmt: skip
            continue
        if cbp is None or cbm is None:
            ctx.warn("w.bad_row", element=element, what=inst.key,
                     reason=_text("r.no_cost", ctx.lang))  # fmt: skip
            continue
        lots.append(
            Lot(
                instrument_key=inst.key,
                open_datetime=opened[1],
                quantity=qty,
                cost_basis_price=cbp,
                cost_basis_money=cbm,
                currency=inst.currency,
            )
        )

    positions: list[Position] = []
    seen: set[str] = set()
    if summary_rows:
        for r in summary_rows:
            pos = _position_from_row(r, ctx, secinfo, rates, as_of)
            if pos is None:
                continue
            if pos.key in seen:
                ctx.warn("w.bad_row", element=element, what=pos.key,
                         reason=_text("r.duplicate_position", ctx.lang))  # fmt: skip
                continue
            seen.add(pos.key)
            positions.append(pos)
        if not lot_rows and positions:
            ctx.warn("w.no_lots")
    elif lot_rows:
        ctx.warn("w.lots_only")
        for acc in lot_sums.values():
            pos = _position_from_lots(acc["rows"], ctx, secinfo, rates, as_of)
            if pos is not None:
                positions.append(pos)
    return positions, lots


def _position_from_row(
    r: dict[str, str],
    ctx: _Ctx,
    secinfo: dict[str, dict[str, str]],
    rates: _Rates,
    as_of: date,
) -> Position | None:
    element = "OpenPosition"
    inst = _instrument(r, ctx, element, secinfo)
    if inst is None:
        ctx.warn("w.bad_row", element=element, what="-", reason=_text("r.no_symbol", ctx.lang))
        return None
    qty = _num(r, "position", ctx, element)
    if qty is None:
        ctx.warn("w.bad_row", element=element, what=inst.key,
                 reason=_text("r.no_quantity", ctx.lang))  # fmt: skip
        return None
    if _s(r, "side").lower() == "short" and qty > 0:
        ctx.warn("w.short_flip", key=inst.key)
        qty = -qty
    mark = _num(r, "markPrice", ctx, element)
    value = _num(r, "positionValue", ctx, element)
    if mark is None and value is not None and qty:
        mark = abs(value) / abs(qty * inst.multiplier)
    if mark is None:
        ctx.warn("w.bad_row", element=element, what=inst.key, reason=_text("r.no_price", ctx.lang))
        return None
    if value is None:
        value = qty * mark * inst.multiplier
    else:
        value = math.copysign(abs(value), qty) if qty else value
    fx = _fx(r, ctx, element, rates, as_of, inst.currency, inst.key)
    value_base = _num(r, "positionValueInBase", ctx, element)
    value_base = (
        math.copysign(abs(value_base), qty) if value_base is not None and qty else (value * fx)
    )
    return Position(
        instrument=inst,
        quantity=qty,
        mark_price=mark,
        market_value=value,
        fx_rate_to_base=fx,
        market_value_base=value_base,
        cost_basis_price=_num(r, "costBasisPrice", ctx, element),
        cost_basis_money=_num(r, "costBasisMoney", ctx, element),
        unrealized_pnl=_num(r, "fifoPnlUnrealized", ctx, element),
    )


def _position_from_lots(
    lot_rows: list[dict[str, str]],
    ctx: _Ctx,
    secinfo: dict[str, dict[str, str]],
    rates: _Rates,
    as_of: date,
) -> Position | None:
    """Add up lot rows of one holding into a position (query without Summary rows)."""
    first = lot_rows[0]
    element = "OpenPosition"
    inst = _instrument(first, ctx, element, secinfo)
    if inst is None:
        return None
    qty = value = cost = pnl = 0.0
    cost_known = pnl_known = True
    for r in lot_rows:
        q = _num(r, "position", ctx, element) or 0.0
        if _s(r, "side").lower() == "short" and q > 0:
            q = -q
        qty += q
        v = _num(r, "positionValue", ctx, element)
        mark = _num(r, "markPrice", ctx, element)
        if v is None and mark is not None:
            v = q * mark * inst.multiplier
        value += math.copysign(abs(v), q) if v is not None and q else 0.0
        c = _num(r, "costBasisMoney", ctx, element)
        cost_known &= c is not None
        cost += c or 0.0
        u = _num(r, "fifoPnlUnrealized", ctx, element)
        pnl_known &= u is not None
        pnl += u or 0.0
    mark = _num(first, "markPrice", ctx, element)
    if mark is None and qty:
        mark = abs(value) / abs(qty * inst.multiplier)
    if mark is None:
        ctx.warn("w.bad_row", element=element, what=inst.key, reason=_text("r.no_price", ctx.lang))
        return None
    fx = _fx(first, ctx, element, rates, as_of, inst.currency, inst.key)
    return Position(
        instrument=inst,
        quantity=qty,
        mark_price=mark,
        market_value=value,
        fx_rate_to_base=fx,
        market_value_base=value * fx,
        cost_basis_price=(cost / (qty * inst.multiplier)) if cost_known and qty else None,
        cost_basis_money=cost if cost_known else None,
        unrealized_pnl=pnl if pnl_known else None,
    )


def _cash(
    sections: dict[str, Element],
    rows: Callable[[str, str], list[dict[str, str]]],
    ctx: _Ctx,
    rates: _Rates,
    as_of: date,
    nav_cash: float | None,
) -> list[CashBalance]:
    element = "CashReportCurrency"
    base = ctx.base
    report_rows = rows("CashReport", element)
    if not report_rows:
        # A missing section and an empty one both leave the cash unknown.
        if nav_cash is not None and abs(nav_cash) > 0.005:
            raise FlexError("missing_cash", lang=ctx.lang, value=f"{nav_cash:,.2f} {base}")
        if "CashReport" not in sections:
            ctx.warn("w.section_absent", section="Cash Report", portal="Cash Report")
        return []
    base_total: float | None = None
    per_ccy: dict[str, float] = {}
    for r in report_rows:
        ccy = _s(r, "currency").upper()
        level = _s(r, "levelOfDetail")
        amount = _num(r, "endingCash", ctx, element)
        if ccy == "BASE_SUMMARY" or level.lower() == "basecurrency":
            if base_total is None:
                base_total = amount
            continue
        if level and level.lower() != "currency":
            ctx.warn("w.unknown_value", value=level, element=element, field="levelOfDetail",
                     fallback="-")  # fmt: skip
            continue
        if not ccy or amount is None:
            ctx.warn("w.bad_row", element=element, what=ccy or "-",
                     reason=_text("r.no_amount", ctx.lang))  # fmt: skip
            continue
        if ccy in per_ccy:
            continue
        per_ccy[ccy] = amount
    if not per_ccy:
        if base_total is None:
            return []
        if abs(base_total) > 1e-9:
            ctx.warn("w.no_currency_breakout", base=base)
            return [CashBalance(currency=base, amount=base_total, amount_base=base_total)]
        return []
    balances = []
    for ccy, amount in per_ccy.items():
        if abs(amount) < 1e-9:
            continue
        rate = rates.get(ccy, as_of)
        if rate is None:
            raise FlexError("missing_fx", lang=ctx.lang, currency=ccy, base=base)
        balances.append(
            CashBalance(
                currency=ccy, amount=amount, fx_rate_to_base=rate, amount_base=amount * rate
            )
        )
    if base_total is not None:
        total = sum(b.amount_base for b in balances)
        if abs(total - base_total) > max(1.0, 0.001 * abs(base_total)):
            ctx.warn("w.cash_mismatch", base=base, total=f"{total:,.2f}", ibkr=f"{base_total:,.2f}")
    return balances


def _trades(
    rows: list[dict[str, str]],
    ctx: _Ctx,
    secinfo: dict[str, dict[str, str]],
    rates: _Rates,
    account_id: str,
) -> list[Trade]:
    element = "Trade"
    trades: list[Trade] = []
    seen: set[str] = set()
    duplicates = canceled = corrections = 0
    for r in rows:
        level = _s(r, "levelOfDetail").upper()
        if level not in ("", "EXECUTION"):
            continue
        ttype = _s(r, "transactionType")
        buy_sell = _s(r, "buySell").upper()
        if ttype in ("TradeCancel", "FracShareCancel") or "(CA.)" in buy_sell:
            canceled += 1
            continue
        inst = _instrument(r, ctx, element, secinfo)
        if inst is None:
            ctx.warn("w.bad_row", element=element, what=_s(r, "transactionID") or "-",
                     reason=_text("r.no_symbol", ctx.lang))  # fmt: skip
            continue
        qty_signed = _num(r, "quantity", ctx, element)
        if qty_signed is None:
            ctx.warn("w.bad_row", element=element, what=inst.key,
                     reason=_text("r.no_quantity", ctx.lang))  # fmt: skip
            continue
        when = _datetime_attr(r, "dateTime", ctx, element)
        trade_date = _date_attr(r, "tradeDate", ctx, element) or (when[0] if when else None)
        if trade_date is None:
            ctx.warn(
                "w.bad_row", element=element, what=inst.key, reason=_text("r.no_date", ctx.lang)
            )
            continue
        if when is None and _s(r, "tradeTime"):
            joined = f"{trade_date:%Y%m%d};{_s(r, 'tradeTime')}"
            try:
                when = _parse_datetime(joined, ctx)
            except _BadDate:
                ctx.warn("w.bad_value", value=_s(r, "tradeTime"), element=element,
                         field="tradeTime")  # fmt: skip
        trade_dt = when[1] if when else datetime(trade_date.year, trade_date.month, trade_date.day)
        trade_id = _s(r, "transactionID") or (
            f"trade:{_s(r, 'tradeID')}" if _s(r, "tradeID") else ""
        ) or _stable_id(account_id, inst.key, trade_dt.isoformat(), qty_signed,
                        _s(r, "tradePrice"))  # fmt: skip
        if trade_id in seen:
            duplicates += 1
            continue
        seen.add(trade_id)
        if ttype == "TradeCorrect":
            corrections += 1
        elif ttype and ttype not in ("ExchTrade", "BookTrade", "FracShare", "DvpTrade"):
            ctx.warn("w.unknown_value", value=ttype, element=element, field="transactionType",
                     fallback="trade")  # fmt: skip
        if "BUY" in buy_sell:
            side = Side.BUY
        elif "SELL" in buy_sell:
            side = Side.SELL
        else:
            if buy_sell:
                ctx.warn("w.unknown_value", value=buy_sell, element=element, field="buySell",
                         fallback="quantity sign")  # fmt: skip
            side = Side.BUY if qty_signed >= 0 else Side.SELL
        price = _num(r, "tradePrice", ctx, element) or 0.0
        proceeds = _num(r, "proceeds", ctx, element)
        if proceeds is None:
            proceeds = -qty_signed * price * inst.multiplier
        fx = _fx(r, ctx, element, rates, trade_date, inst.currency, trade_id)
        commission = _num(r, "ibCommission", ctx, element) or 0.0
        comm_ccy = _s(r, "ibCommissionCurrency").upper()
        if commission and comm_ccy and comm_ccy != inst.currency:
            comm_rate = rates.get(comm_ccy, trade_date)
            if comm_rate is None or not fx:
                ctx.warn("w.commission_ccy", trade=trade_id, ccy=comm_ccy,
                         trade_ccy=inst.currency)  # fmt: skip
                commission = 0.0
            else:
                commission = commission * comm_rate / fx
        oc = _s(r, "openCloseIndicator").upper()
        is_opening = True if oc == "O" else False if oc == "C" else None
        trades.append(
            Trade(
                trade_id=trade_id,
                account_id=account_id,
                instrument=inst,
                trade_datetime=trade_dt,
                trade_date=trade_date,
                side=side,
                quantity=abs(qty_signed),
                price=price,
                proceeds=proceeds,
                commission=commission,
                currency=inst.currency,
                fx_rate_to_base=fx,
                realized_pnl=_num(r, "fifoPnlRealized", ctx, element),
                is_opening=is_opening,
                codes=[c.strip() for c in _s(r, "notes").split(";") if c.strip()],
            )
        )
    if duplicates:
        ctx.warn("w.duplicate", count=duplicates, element=element)
    if canceled:
        ctx.warn("w.canceled", count=canceled)
    if corrections:
        ctx.warn("w.corrections", count=corrections)
    return trades


def _cash_type(raw: str, ctx: _Ctx) -> CashTransactionType:
    norm = re.sub(r"[^a-z0-9]", "", raw.lower())
    kind = _CASH_TYPES.get(norm)
    if kind is None:
        ctx.warn("w.unknown_value", value=raw or "-", element="CashTransaction", field="type",
                 fallback="other")  # fmt: skip
        return CashTransactionType.OTHER
    return kind


def _cash_transactions(
    rows: list[dict[str, str]],
    ctx: _Ctx,
    secinfo: dict[str, dict[str, str]],
    rates: _Rates,
    account_id: str,
) -> list[CashTransaction]:
    element = "CashTransaction"
    out: list[CashTransaction] = []
    seen: set[str] = set()
    duplicates = 0
    for r in rows:
        level = _s(r, "levelOfDetail").upper()
        if level not in ("", "DETAIL"):
            continue  # SUMMARY rows repeat the detail rows
        amount = _num(r, "amount", ctx, element)
        if amount is None:
            ctx.warn("w.bad_row", element=element, what=_s(r, "transactionID") or "-",
                     reason=_text("r.no_amount", ctx.lang))  # fmt: skip
            continue
        when = _datetime_attr(r, "dateTime", ctx, element)
        day = (
            when[0]
            if when
            else _date_attr(r, "settleDate", ctx, element)
            or _date_attr(r, "reportDate", ctx, element)
        )
        if day is None:
            ctx.warn("w.bad_row", element=element, what=_s(r, "transactionID") or "-",
                     reason=_text("r.no_date", ctx.lang))  # fmt: skip
            continue
        kind = _cash_type(_s(r, "type"), ctx)
        ccy = (_s(r, "currency") or ctx.base).upper()
        inst = _instrument(r, ctx, element, secinfo) if _s(r, "symbol") else None
        if kind is CashTransactionType.DEPOSIT_WITHDRAWAL:
            # These descriptions can name the sending bank or person: never keep them.
            description = _text("deposit" if amount >= 0 else "withdrawal", ctx.lang)
        else:
            description = _s(r, "description")
        tx_id = _s(r, "transactionID") or _stable_id(
            account_id, day, kind.value, amount, ccy, _s(r, "conid"), _s(r, "actionID")
        )
        if tx_id in seen:
            duplicates += 1
            continue
        seen.add(tx_id)
        out.append(
            CashTransaction(
                transaction_id=tx_id,
                account_id=account_id,
                date=day,
                type=kind,
                amount=amount,
                currency=ccy,
                fx_rate_to_base=_fx(r, ctx, element, rates, day, ccy, tx_id),
                instrument_key=inst.key if inst else None,
                description=description,
            )
        )
    if duplicates:
        ctx.warn("w.duplicate", count=duplicates, element=element)
    return out


def _dividend_accruals(
    rows: list[dict[str, str]], ctx: _Ctx, secinfo: dict[str, dict[str, str]]
) -> list[DividendAccrual]:
    element = "OpenDividendAccrual"
    out = []
    for r in rows:
        inst = _instrument(r, ctx, element, secinfo)
        ex_date = _date_attr(r, "exDate", ctx, element)
        gross = _num(r, "grossAmount", ctx, element)
        qty = _num(r, "quantity", ctx, element)
        if inst is None or ex_date is None or gross is None or qty is None:
            reason = (
                "r.no_symbol"
                if inst is None
                else "r.no_date"
                if ex_date is None
                else ("r.no_amount" if gross is None else "r.no_quantity")
            )
            ctx.warn("w.bad_row", element=element, what=inst.key if inst else "-",
                     reason=_text(reason, ctx.lang))  # fmt: skip
            continue
        out.append(
            DividendAccrual(
                instrument_key=inst.key,
                ex_date=ex_date,
                pay_date=_date_attr(r, "payDate", ctx, element),
                quantity=qty,
                gross_amount=gross,
                net_amount=_num(r, "netAmount", ctx, element),
                currency=inst.currency,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _archive(archive_dir: Path, body: bytes, label: str, now: datetime) -> Path:
    """Keep the statement exactly as received (gzip, owner-only), so it can be
    parsed again after a parser fix."""
    archive_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = archive_dir / f"flex-{label}-{now:%Y%m%dT%H%M%S}.xml.gz"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(gzip.compress(body))
    return path


class IBKRFlexAdapter:
    """Reads the Activity Flex statement through the Flex Web Service.

    Each ``fetch`` requests ``lookback_days`` ending on the last business day
    before today (US Eastern), because activity statements are produced once a
    day after the close. Trades and cash transactions are merged by id in the
    store, so overlapping windows are harmless."""

    name = "ibkr_flex"

    def __init__(
        self,
        client: FlexClient,
        *,
        lookback_days: int = 30,
        account_id: str | None = None,
        archive_dir: Path | None = None,
        lang: str = "en",
        today: Callable[[], date] | None = None,
    ):
        if not 1 <= lookback_days <= MAX_RANGE_DAYS:
            raise ValueError(f"lookback_days must be 1..{MAX_RANGE_DAYS}")
        self.client = client
        self.lookback_days = lookback_days
        self.account_id = account_id
        self.archive_dir = archive_dir
        self.lang = lang
        self._today = today or (lambda: datetime.now(EASTERN).date())
        self.last_archive: Path | None = None

    def period(self) -> tuple[date, date]:
        end = last_business_day(self._today())
        return end - timedelta(days=self.lookback_days - 1), end

    def fetch(self) -> BrokerStatement:
        start, end = self.period()
        body = self.client.fetch_xml(start, end)
        if self.archive_dir is not None:
            try:
                self.last_archive = _archive(self.archive_dir, body, f"{end:%Y%m%d}", _utcnow())
            except OSError as exc:
                raise FlexError(
                    "archive_failed", lang=self.lang, path=str(self.archive_dir),
                    reason=exc.strerror or type(exc).__name__, detail=repr(exc),
                ) from exc  # fmt: skip
        return parse_flex_statement(
            body,
            lang=self.lang,
            account_id=self.account_id,
            source=self.name,
            expected_period=(start, end),
        )


class IBKRFlexFileAdapter:
    """Reads a Flex XML file the user downloaded from the portal by hand."""

    name = FILE_SOURCE

    def __init__(self, path: str | Path, *, account_id: str | None = None, lang: str = "en"):
        self.path = Path(path).expanduser()
        self.account_id = account_id
        self.lang = lang

    def fetch(self) -> BrokerStatement:
        try:
            body = self.path.read_bytes()
        except OSError as exc:
            raise FlexError(
                "file_missing", lang=self.lang, path=str(self.path),
                reason=exc.strerror or type(exc).__name__,
            ) from exc  # fmt: skip
        return parse_flex_statement(
            body, lang=self.lang, account_id=self.account_id, source=self.name
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "FLEX_HOST_POLICY",
    "FLEX_SETUP_STEPS",
    "FlexClient",
    "FlexError",
    "FlexGuard",
    "FlexGuardState",
    "IBKRFlexAdapter",
    "IBKRFlexFileAdapter",
    "SetupStep",
    "error_for_code",
    "flex_account_profile",
    "flex_setup_steps",
    "last_business_day",
    "parse_flex_statement",
    "parse_flex_statements",
    "settings_fingerprint",
]
