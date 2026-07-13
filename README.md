# Hub-and-Spoke Research Coordinator (Claude Agent SDK)

A minimal, legible teaching artifact: one coordinator *agent* (the **hub**) decomposes a
topic and **auto-invokes** stateless subagents (the **spokes**) to research it, aggregates
their output, and iteratively refines coverage until it is complete.

Built on the **Claude Agent SDK** (`claude-agent-sdk`) — the coordinator does not run a
hand-wired sequence; it delegates to subagents on its own via the built-in `Task` tool.

## Architecture

```
                        ┌───────────────────────────────┐
                        │   COORDINATOR (main agent)    │
                        │            the hub            │
                        │                               │
                        │  decompose → delegate(Task) → │
                        │  aggregate → assess → refine  │
                        └───────────────────────────────┘
                                     │  Task tool
             the ONLY agent holding  │  (auto-invocation)
             the Task tool ──────────┤
                                     ▼
        ┌──────────────────┬──────────────────┬─────────────────────┐
        ▼                  ▼                  ▼                     ▼
  ┌────────────┐    ┌────────────┐    ┌──────────────────┐   (repeat per subtopic /
  │    web_    │    │    doc_    │    │    coverage_     │    on refinement)
  │ researcher │───▶│  analyzer  │    │    evaluator     │
  │ [WebSearch]│    │  [no web]  │    │  [independent]   │
  └────────────┘    └────────────┘    └──────────────────┘
        ▲                  ▲                  ▲
        └──── each spoke = its own isolated context window ────┘
              (no shared memory; no spoke-to-spoke calls;
               only final results return to the hub)
```

- **Hub-and-spoke.** Only the coordinator is given the `Task` tool, so only it can spawn
  subagents. Spokes never call each other, and only a spoke's final result returns to the
  hub. Communication routes through the hub — enforced by the SDK, not by us.
- **Subagent isolation.** Each `AgentDefinition` runs in its own context window with no
  shared memory. The context a spoke needs — its subtopic, the overall goal, and relevant
  prior findings — is threaded in **explicitly** by the coordinator inside the `Task`
  prompt it sends (visible in the Task tool inputs).
- **Coordinator owns decomposition / aggregation / refinement.** These are its own
  reasoning (see `COORDINATOR_SYSTEM` in `coordinator.py`). The coverage evaluator is a
  **separate isolated subagent**, so it can flag categories that were *never decomposed*.

## Prerequisites

The Agent SDK drives the [Claude Code](https://code.claude.com) CLI under the hood, so you
need more than a pip package:

1. **Node.js** and the **Claude Code CLI**: `npm install -g @anthropic-ai/claude-code`
2. **Python deps**: `pip install -r requirements.txt`
3. **Auth**: copy `.env.example` to `.env` and set your key:

   ```bash
   cp .env.example .env
   # then edit .env:  ANTHROPIC_API_KEY=sk-ant-...
   ```

   `coordinator.py` loads `.env` at startup via `python-dotenv`. (An exported
   `ANTHROPIC_API_KEY` or a `claude` login also works.)

## Run

```bash
python coordinator.py "renewable energy technologies"
```

The run streams a **delegation trace** that makes the hub-and-spoke flow legible — for
each spoke it shows *who* is called, *why*, *what context the hub threaded in*, *when* it
finishes (and at what token cost), and *what it returned*:

```
======================================================================
RESEARCH: electric vehicles
======================================================================

[coordinator] I'll break this into a few key subtopics and delegate each one.

[1] DELEGATE -> web_researcher
      why:            Research EV battery technology and range
      context by hub: Subtopic: Battery tech. Overall goal: ... Prior findings: (none yet)
      -> web_researcher completed  (1842 tok, 1 tool calls, 3120 ms)
      -> web_researcher returned: - Solid-state batteries nearing commercialization ...

[2] DELEGATE -> doc_analyzer
      why:            Structure the battery findings into a section
      context by hub: Findings to analyze: - Solid-state batteries ...
      -> doc_analyzer completed  (612 tok, 0 tool calls, 900 ms)
      -> doc_analyzer returned: EV battery tech is shifting toward solid-state ...

[3] DELEGATE -> coverage_evaluator
      why:            Judge breadth of coverage
      -> coverage_evaluator completed  (430 tok, 0 tool calls, 700 ms)
      -> coverage_evaluator returned: {"per_subtopic": {...}, "completeness": 0.8}
----------------------------------------------------------------------
[run complete] 8 turns, 21400 ms, cost $0.0123
```

…followed by the final report. The `[run complete]` line reports the run's **total cost**.

> Note: the delegation appears in the SDK stream as an `Agent` tool call (its
> `subagent_type` names the spoke); `TaskNotificationMessage` reports each spoke's
> completion and usage; and a `ToolResultBlock` carries what it returned. `main()` still
> contains a leftover six-technology `assert` that only fires for topics containing
> "renewable" — in low-cost prototype mode (2-3 subtopics, single pass) that assertion is
> expected to fail, so prefer a non-"renewable" topic like `electric vehicles`.

## Workflow vs. agent — what changed, and why the invariants still hold

The earlier version of this repo was a **workflow**: Python code hard-coded the call
sequence (`decompose` → `for` loop → `assess` → refine). This version is an **agent**: the
coordinator LLM *decides* what to invoke and when, through the `Task` tool. That is what
"auto-invoke" means.

Moving to the Agent SDK makes the invariants **framework-native** rather than something we
implement by hand: isolation is a real separate context window per subagent, and
hub-and-spoke falls out of only the coordinator holding `Task`. The trade is a heavier
runtime (Claude Code CLI + Node) and an async entry point.

## Diagnostic note — the failure mode this design targets

If the first pass only surfaces **solar + wind**, the root cause is the **coordinator's
decomposition, not the subagents.** Each spoke researches exactly the subtopic it is
handed and does it well — a subtopic that was never created can never be researched.
Narrow decomposition is the failure mode.

The `coverage_evaluator` subagent is deliberately independent (its own context) and
reports `missing_categories`: categories a comprehensive treatment requires but that were
**never decomposed**. That makes the gap traceable to the decomposition step rather than
blaming a spoke. The coordinator's refinement loop then **expands the decomposition** —
adding those missing categories as new subtopics and re-delegating — which is what drives
completeness to 1.0. Refining the decomposition, not the subagents, closes the gap.

## Variant — context passing with structured metadata (`coordinator_structured.py`)

`coordinator.py` targets *decomposition* breadth. Its sibling `coordinator_structured.py`
targets a different failure mode: **attribution**. When a synthesis agent produces unsourced
claims, the root cause is almost always that the coordinator passed *content without its
metadata* — so the synthesis agent had nothing to cite with.

The fix is to make every research result a structured **`Finding`** record that separates
*content* from *source attribution*:

```python
Finding = { claim, analysis,                        # content
            source_url, source_title,               # web metadata
            document_name, page_number,             # document metadata
            confidence, retrieved_by }              # provenance
```

Two research spokes run **in parallel** (one coordinator turn) and each fills the metadata
half it owns: `web_researcher` (`WebSearch` only) sets `source_url`/`source_title`;
`doc_analyzer` (no tools — it reads document *text* threaded in by the hub, with `--- Page N
---` markers) sets `document_name`/`page_number`. The coordinator then forwards **both
complete `Finding` arrays, verbatim with all metadata intact**, to a `synthesis_agent` that
must end every factual sentence with an inline citation. An independent `attribution_verifier`
subagent re-reads the report alone and returns JSON flagging any orphaned (uncited) claim.

```bash
python coordinator_structured.py "electric vehicles"
```

Watch the `context by hub:` line for the `synthesis_agent` delegation — it shows the full
records (URLs, page numbers) crossing the hub. **The failure mode is deliberate to expose:**
if you make the coordinator pass only the bare `claim` text, the report loses its citations
and `attribution_verifier` returns `"all_attributed": false`. That proves the bug lives in
the coordinator's context passing, not in the synthesis prompt. Kept token-frugal (Haiku,
thinking disabled, one subtopic, one 3-page doc, single pass) — a learning POC, not an
exhaustive tool.

## Variant — programmatic preconditions (`preconditions.py`)

The coordinators are about *delegation*. This standalone demo isolates a safety idea:
an action tool (`process_refund`) must not run unless a **precondition** holds — a valid,
eligible customer id, established via `validate_customer`. Both are ordinary tools the
agent calls. The lesson is **where** you enforce that check.

Asking the model in the system prompt ("always validate first") is *advisory* — the model
can skip it, be jailbroken, or simply be buggy. A **programmatic** check refuses to proceed
regardless. The demo shows the precondition at two altitudes:

- **In-tool check** — `process_refund`'s own body re-checks the precondition and refuses.
  Reliable *if the tool code is correct*.
- **Harness gate** — a `can_use_tool` callback the SDK invokes **before** the tool runs;
  it denies the call so the tool body never executes. Enforced by the framework, outside
  the tool — it holds even when the tool has no internal check and the agent was told to
  skip validation. This is the star.

To make the contrast deterministic (not dependent on the model choosing to misbehave), the
agent is prompted as an "automated processor" that calls `process_refund` directly. Three
modes each isolate one enforcement layer:

```bash
python preconditions.py --compare        # prompt vs tool vs gate on the same request
python preconditions.py --scenario happy # a valid refund, allowed after validation
```

| mode | guard | result on the default `unknown` request |
|------|-------|------------------------------------------|
| `prompt` | none (NL only) | **refund executes** for unknown customer — the failure mode |
| `tool` | in-tool check | `process_refund` body refuses; ledger stays empty |
| `gate` (default) | harness gate (in-tool check **off**) | `GATE DENY` fires *before* the tool runs — proving the harness, not the tool, is what stops it |

Two SDK gotchas the code documents inline: `can_use_tool` is only consulted when
`permission_mode != bypassPermissions`, **and** a tool pre-approved in `allowed_tools`
bypasses the gate — so gate mode deliberately leaves `process_refund` out of `allowed_tools`
to route every refund through the precondition. A final Python assertion on an in-memory
`LEDGER` proves no ineligible refund executed under the guarded modes (and reports, rather
than asserts, the prompt-mode failure so it stays visible). Token-frugal — Haiku, thinking
disabled, in-memory data, one request per run.

## `hooks.py` — PostToolUse normalises, PreToolUse enforces

Where `preconditions.py` guards with `can_use_tool`, this one guards with **hooks**, and shows
why the difference is not stylistic. A hook is code that *runs*; a prompt is a request the model
may *decline*. Where the hook sits in the tool lifecycle decides what it is capable of:

| hook | fires | can it stop the action? | good for |
|------|-------|-------------------------|----------|
| `PreToolUse` | **before** the tool | **yes** — `deny`, or `allow` + `updatedInput` to rewrite the args | policy: thresholds, prerequisites |
| `PostToolUse` | after the tool, **before the model reads the result** | no — the money already moved | data: replace the result via `updatedToolOutput` |

```bash
python hooks.py --selftest                     # normalisers, offline, no API spend
python hooks.py --demo normalize --compare     # raw vs normalised, same request
python hooks.py --demo policy                  # threshold + AML-prerequisite hooks
python hooks.py --demo policy --clamp          # rewrite the amount instead of denying
python hooks.py --demo bypass                  # can_use_tool vs PreToolUse hook
```

**normalize** — three sealed "vendor" MCP tools return the same orders in three shapes (epoch +
numeric status, ISO 8601 + English, DD/MM/YYYY + single letter). Hook off, Haiku hallucinates
vendor A's epoch date — `2026-03-22` on one run, `2026-02-08` on the next, ground truth
`2026-03-05`. *A different wrong answer each time* is the point: that variance is what a hook
removes by construction. Hook on, all three land in one schema and the run costs ~3× less.

**policy** — a `PreToolUse` hook denies refunds over $500 (or, with `--clamp`, rewrites them down
to $500 via `updatedInput`), and blocks `transfer_funds` until `aml_check` has *passed* for that
account in this session. The pass is recorded by a **`PostToolUse` hook watching the tool, not by
the tool body** — observation lives outside the thing observed. `ACC-BAD` fails its check and
stays blocked forever: *"the check ran"* and *"the check passed"* are different properties.

**bypass** — the payoff, and the reason to reach for hooks over `can_use_tool`. Same policy, same
request, `permission_mode="bypassPermissions"` with the tool pre-approved in `allowed_tools`.
`can_use_tool` is **never consulted** and the $900 refund executes. The `PreToolUse` hook fires
anyway and blocks it. Permission callbacks are subject to permission settings; hooks are not.

Three findings the code documents inline because they cost real debugging time:
- **`updatedToolOutput` replaces the result; `additionalContext` only appends.** Reach for the
  latter and the model sees your clean copy *and* the original garbage.
- **`tool_response` reaches the hook as a bare list of content blocks**, not the
  `{"content": [...]}` envelope the tool returned. Assume the envelope and your extractor finds
  nothing, returns `{}`, and the hook silently no-ops — *which looks exactly like a hook that
  works*. Log inside it (`--trace-hooks`); assert on the outcome, never on registration.
- **Shrink the tool surface first.** Built-in tools are on by default; leave `Bash` next to a
  guarded `process_refund` and your policy is theatre, and a crowded tool list also gets deferred
  behind `ToolSearch` so the model may never load your MCP tools at all (`disallowed_tools`).
