"""Page modules of the web UI and how they plug into the shell.

Adding a page module (for example ``routes/portfolio.py``) takes these steps:

1. **Router.** In ``web/routes/<name>.py`` define ``router = APIRouter()`` and
   add one line to ``ROUTERS`` below, after the shell::

       from . import portfolio
       ROUTERS = [shell.router, portfolio.router]

   ``create_app`` includes the routers in this order, then the shell's
   fallback for ``/`` (so a module that defines ``/`` wins over the fallback,
   which only redirects to the setup or jobs page).

2. **Navigation.** ``NAV`` below already lists every top-level page with its
   path. An entry appears in the header only when some router serves
   ``GET <path>``, so the header never links to a page that does not exist
   yet. Its label is the catalogue key ``shell.nav.<key>``. The page owning
   ``/`` should send the user to ``/setup`` while the app is not usable: call
   ``shell.needs_setup(engine.status())`` and return
   ``RedirectResponse("/setup", 303)`` when it is true.

3. **Templates.** Put them in ``web/templates/<name>/``. Each page template
   starts with::

       {% extends "base.html" %}
       {% import "macros/ui.html" as ui with context %}
       {% block title %}{{ t("portfolio.holdings.title") }}{% endblock %}
       {% block content %} ... {% endblock %}

   ``with context`` is required: the macros use ``t``, ``csrf_token`` and the
   formatting functions. Macro files: ``macros/ui.html`` (badges, finding
   card, tables, empty state, section-missing notice, form helpers),
   ``macros/charts.html`` (bars, stacked bar, heatmap, sparkline) and
   ``macros/jobs.html`` (job progress panel). Each file's header comment lists
   its macros and their arguments.

4. **Styles.** Put rules for the module's pages in ``web/static/<name>.css``
   and add ``"<name>"`` to the stylesheet loop in ``templates/base.html``;
   shared rules are in ``web/static/app.css``. The content security policy
   allows no inline styles.

5. **Text.** Add ``web/locales/<name>.en.json`` and ``<name>.zh.json``. Every
   key starts with ``<name>.``; both files must define the same keys (a test
   checks every area). Shared words (severities, data flags, buttons, units)
   are under ``common.`` already; reuse them.

6. **Engine, store, language, translation.** Import from ``web.deps``:

   * ``EngineDep`` / ``get_engine(request)``: the engine (``.config``,
     ``.store``, ``.status()``);
   * ``StoreDep`` / ``get_store(request)``: the ``Store``;
   * ``ConfigDep`` / ``get_config(request)``: the effective ``Config``;
   * ``LangDep`` / ``get_lang(request)``: ``"en"`` or ``"zh"``;
   * ``TDep`` / ``get_t(request)``: ``t(key, **params)`` for text built in
     Python (flash messages, JSON for scripts);
   * ``JobsDep`` / ``get_jobs(request)``: the ``JobManager``;
   * ``page(request, "<name>/x.html", {...}, status_code=200)``: renders a
     template with the shared context. Templates get ``t``, ``lang``,
     ``csrf_token``, ``md`` (Markdown, raw HTML disabled), and the formatters
     ``num``, ``pct``, ``money``, ``date``, ``datetime``.

7. **Forms.** Anything that changes state is a POST form that includes
   ``{{ ui.csrf_field() }}``; scripts send the token in the ``X-CSRF-Token``
   header (read it from ``<meta name="csrf-token">``). The middleware refuses
   unsafe requests without it. After a successful POST, redirect with status
   303.

8. **Errors.** ``raise HTTPException(404)`` renders the shell's error page in
   the layout. Use ``ui.section_missing(name, facts.section_errors)`` when a
   facts section is ``None`` and ``ui.empty_state(...)`` when there is no
   data at all.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..deps import NavItem
from . import activity, portfolio, shell

# Top-level pages, in header order.
NAV: list[NavItem] = [
    NavItem("review", "/"),
    NavItem("holdings", "/holdings"),
    NavItem("risk", "/risk"),
    NavItem("events", "/events"),
    NavItem("theses", "/theses"),
    NavItem("alerts", "/alerts"),
    NavItem("settings", "/settings"),
]

# Included in this order by ``create_app``; page modules append one line each.
ROUTERS: list[APIRouter] = [shell.router, activity.router, portfolio.router]

__all__ = ["NAV", "ROUTERS"]
