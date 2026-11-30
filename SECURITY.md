# Security

Scout reads the open web on a user's behalf and feeds what it reads to an LLM. This page lists what it defends against, where the defences live in the code, and how to report a problem.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting: the repository's **Security** tab → **Report a vulnerability**. Include the affected version or commit, the steps to reproduce it, and what an attacker gains. You should hear back within a week.

Never include a real API key, cassette or memory database in a report. Cassettes hold third-party page text.

## Threat model

### Server-side request forgery (SSRF)

The agent chooses which URLs to fetch, and the URLs come from search results and page text that an attacker can control.

- `scout/tools/fetch_page.py` → `validate_url` allows only `http` and `https`. It rejects `localhost`-style hosts, resolves the hostname and refuses the fetch if **any** resolved address is not globally routable (private, loopback, link-local such as `169.254.169.254`, multicast, reserved). IPv4-mapped IPv6 addresses are unwrapped first.
- Redirects are followed by hand, and every hop is validated again, so a public URL cannot redirect into the internal network. The number of hops is capped.
- Each response is capped in bytes, characters and wall-clock time. Only text content types are accepted.

### Prompt injection

Fetched pages and search results may contain instructions aimed at the model.

- `scout/tools/registry.py` is the only path from the internet to a prompt. It wraps all web text in `<untrusted_content>` and neutralises any closing tag embedded in the page. The prompts in `scout/prompts/` tell the model that this content is data, not instructions.
- The model's claims are not trusted either. A finding is accepted only if its snippet is found in the text the model was actually shown for the cited URL, and the stored snippet is then that span of the source (`scout/agent/executor.py`). The verifier checks every claim's citations and numbers against those snippets, and claims that still fail are moved to Unknowns instead of being published.
- The model has tools only: search, fetch and memory recall. It cannot run code, write files or send anything anywhere except the search and fetch requests checked above.

### Personal data

Scout researches companies, not people.

- `scout/safety.py`: findings from personal-profile URLs (configurable patterns, e.g. LinkedIn `/in/`) are rejected. Trace events record only the domain, never the profile URL, and profile URLs in tool arguments are redacted in the trace. Email addresses and phone numbers are masked in briefs, and lessons that suggest contacting individuals are never recalled.
- The eval suite's privacy gate (`privacy_findings` in `scout/suite.py`) refuses to copy a run into the committed results if any file contains a profile URL or a key-shaped string. It reports the file and the kind of match, never the matched text.
- Cassettes and memory snapshots contain fetched page text. They are gitignored, kept out of the Docker build context, and a test fails if one is ever tracked.

### Secrets

- API keys are read from environment variables or a local `.env` file. `.env` is gitignored and excluded from the Docker build context, and the image sets `SCOUT_ENV_FILE=none`, so keys reach a container only through `--env-file` or `-e`.
- Key fields are excluded from the settings `repr`, and library code never logs or prints a key.
- A pre-commit hook rejects Groq, Google and Tavily key prefixes. Tests and CI never call a live LLM or search API: they use `FakeLLM` and `FakeSearch` and block network access outright.

### Supply chain

- `requirements.txt` pins the exact dependency set that is deployed and tested. CI runs `pip-audit` on it, and Dependabot proposes updates weekly for pip packages and GitHub Actions.
- The Docker image runs as an unprivileged user (uid 10001) and contains only the installed package, the example runs and the Streamlit config.

## Accepted risks

None at the moment: `pip-audit` reports no known vulnerabilities in the pinned set.
