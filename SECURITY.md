# Security

## Reporting a vulnerability

Report it privately through GitHub's private vulnerability reporting on this
repository: the **Security** tab, then **Report a vulnerability**. Please do
not open a public issue for it.

Never put a Flex token, an API key, a broker account number or real positions
in a report, an issue or a log you attach. Use made-up values; the files under
`tests/fixtures/` show the formats.

## Threat model

- **One user, one machine.** `pfr serve` has no login. It listens on a
  loopback address only, and only the person signed in to the computer is
  meant to use it.
- **Other websites are kept out.** A page open in the same browser cannot use
  the app: requests must be addressed to a loopback name (`Host`), requests
  another site starts are refused (`Sec-Fetch-Site`, and `Origin` or
  `Referer` for anything that changes data), and every form needs a CSRF
  token bound to a session cookie.
- **Other programs of the same OS user are not a boundary.** They can read
  the settings folder (tokens, keys, holdings) directly, so the app does not
  try to defend against them. The web app still cannot set which program
  runs as an LLM backend or which file a broker reads: those settings are
  changed in `config.toml` only.
- **Model output is untrusted.** Text an LLM writes is shown without raw
  HTML, and a link in it stays clickable only when it points to a document
  the app itself fetched.
- **No trading.** The app never places, changes or cancels orders. The IBKR
  Flex Web Service it reads is read-only.

## In scope

- The web app: the request checks above, cross-site scripting, a model or a
  data source getting a link, script or setting into a page.
- Secrets and holdings leaving the machine other than as
  [docs/PRIVACY.md](docs/PRIVACY.md) describes, or being written to a file
  readable by other OS users.
- Parsing of broker files, Flex statements and data-source responses.

Out of scope: anything that needs write access to the settings folder or to
`config.toml`, other programs running as the same OS user, a server you expose
beyond loopback yourself (for example with a proxy), and the security of the
broker, the data providers and the LLM vendors.
