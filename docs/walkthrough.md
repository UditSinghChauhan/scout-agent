# Walkthrough: patterns and a sample run

## Agentic patterns map

| Pattern | Where |
|---|---|
| Plan-and-Execute | [`planner.py`](../scout/agent/planner.py) writes the plan, [`orchestrator.py`](../scout/agent/orchestrator.py) runs it |
| ReAct (think → act → observe) | [`executor.py`](../scout/agent/executor.py), JSON action protocol in [`prompts/executor.md`](../scout/prompts/executor.md) |
| Tool use | [`tools/registry.py`](../scout/tools/registry.py) (name, description, JSON argument schema per tool) |
| Critic routing (conditional edges) | [`critic.py`](../scout/agent/critic.py) + `Orchestrator._execute`: complete / retry / follow-up / unknown |
| Self-verification | [`verifier.py`](../scout/agent/verifier.py): deterministic checks, one LLM revision pass |
| Reflexion-style lessons | [`reflector.py`](../scout/agent/reflector.py) + lesson ranking in [`memory/store.py`](../scout/memory/store.py) |
| Human feedback | 👍/👎 per section → [`insights.py`](../scout/insights.py) `apply_feedback` (source scores + lesson votes) |
| Provider router / failover | [`router.py`](../scout/router.py), routing table in [`config.py`](../scout/config.py) |

## Sample input and output

From [`examples/20260927-155410-bc87`](../examples/20260927-155410-bc87/) (run 1: sales prospect, cold start):

**Goal:** "We sell a campus hiring-challenge platform. Research Zoho as a prospect and tell us how to pitch."

**Plan excerpt** (Sales prospect):
1. What is Zoho's overall company size, headquarters location, and global office footprint?
2. How many university recruitment programs, campus hiring events, or graduate‑entry roles does Zoho run annually, and which campuses are targeted?
3. What talent acquisition tools, assessment platforms, or hiring‑challenge solutions does Zoho currently use or mention in its tech stack?

**Trace excerpt** (run 2, step 2, from [`trace.jsonl`](../examples/20260927-163916-c8fa/trace.jsonl)):
```text
tool_call  web_search(query="Zoho technology stack programming languages frameworks databases engineering blog")
tool_call  fetch_page(url="https://www.zdnet.com/article/zoho-full-stack-operating-system-and-data-protector")
critique   retry: "The executor failed to identify the primary backend language (Java) and specific CI/CD tools, relying on a low-quality aggregator..."
retry      new approach: search 'Zoho engineering blog Java' ... and fetch pages from zoho.com/insights or zoho.com/blog
tool_call  web_search(query="Zoho engineering blog Java backend technology stack Spring")
```

**Brief excerpt** ([`report.md`](../examples/20260927-155410-bc87/report.md)):
> **Score:** Fit 70/100
>
> **Key takeaways**
> - Their existing recruitment stack (Zoho Recruit) integrates with HackerEarth assessments, showing openness to third‑party testing tools and a need for scalable campus‑hiring solutions. [1][2]
> - Key risk is that Zoho already has in‑house assessment features and no publicly identified senior owners of campus hiring, which may slow adoption and decision‑making. [3][4]

Full files: [report.md](../examples/20260927-155410-bc87/report.md) · [trace.jsonl](../examples/20260927-155410-bc87/trace.jsonl) · [metrics.json](../examples/20260927-155410-bc87/metrics.json). Other examples: [run 2, interview prep partly from memory](../examples/20260927-163916-c8fa/), [run 3, Freshworks with injected lessons](../examples/20260927-165252-222e/), [run 4, the interview question asked again](../examples/20260927-175700-2f13/), [a competitor run with a retry and honest Unknowns](../examples/20260927-091106-7ac2/), [Freshworks interview prep recorded after the provenance check](../examples/20261129-031659-d651/).

## The demo UI

![Verdict card and grouped metrics](img/verdict-metrics.png)

![Trust panel: each claim expands to its cited snippet](img/trust-panel.png)

Replay opens on the finished example with the most plan steps answered (steps whose evidence the brief cites); runs with at least 3 Unknowns or under half the plan answered stay in the list, labelled "honest failure". Light, dark and mobile: [light](img/replay-light.png) · [dark](img/replay-dark.png) · [390 px](img/replay-mobile.png). The images and the GIF are regenerated with `python scripts/capture_demo.py` (needs `pip install -e '.[capture]'`, `python -m playwright install chromium` and ffmpeg).
