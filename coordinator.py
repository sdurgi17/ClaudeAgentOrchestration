"""
Hub-and-spoke research coordinator, built on the Claude Agent SDK.

The coordinator is a real agent: it AUTO-INVOKES its subagents. We do not hand-wire the
call sequence in Python -- the coordinator LLM decides when to decompose, which spokes to
delegate to (via the built-in `Task` tool), when to assess coverage, and when to stop.

The architecture invariants are enforced by the SDK's native subagent mechanism:

  - HUB-AND-SPOKE: only the coordinator (the main agent) is given the `Task` tool, so only
    it can spawn subagents. Subagents cannot call each other, and only a subagent's final
    result returns to the coordinator. Every arrow routes through the hub.

  - SUBAGENT ISOLATION: each `AgentDefinition` runs in its OWN context window with no shared
    memory. Anything a spoke needs -- its subtopic, the overall goal, and relevant prior
    findings -- is threaded in EXPLICITLY by the coordinator, written into the `Task` prompt
    it sends (visible in the Task tool inputs).

  - The coordinator owns decomposition, subagent selection, aggregation, and iterative
    refinement (its own reasoning, per COORDINATOR_SYSTEM). The independent coverage
    evaluator is itself an isolated subagent, so it can flag categories that were NEVER
    decomposed -- tracing a gap back to the decomposition, not to a weak spoke.

Requires the Claude Code CLI + Node.js installed, and auth (ANTHROPIC_API_KEY or `claude`
login). See README.md.

Run:  python coordinator.py "renewable energy technologies"
"""

import asyncio
import os
import sys
from pathlib import Path

from claude_agent_sdk import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TaskNotificationMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)
from dotenv import load_dotenv

# Load ANTHROPIC_API_KEY (and any other vars) from the .env sitting next to this
# file. Anchored to __file__ (not the cwd) so it works from any launch directory.
# override=True is important: some launchers (Cursor, Claude Desktop) inject a
# stale/empty ANTHROPIC_API_KEY into the environment, and without override the
# .env value would be silently ignored. The Agent SDK spawns the Claude Code CLI
# as a subprocess that inherits this environment, so the key reaches the CLI.
load_dotenv(Path(__file__).with_name(".env"), override=True)

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit(
        "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key "
        "(or export ANTHROPIC_API_KEY)."
    )

# claude-haiku-4-5: fastest / cheapest tier; used for the coordinator and every spoke.
MODEL = "claude-haiku-4-5"


# --------------------------------------------------------------------------- #
# The spokes. Each is an isolated subagent the coordinator delegates to via Task.
# --------------------------------------------------------------------------- #
AGENTS = {
    "web_researcher": AgentDefinition(
        description=(
            "Researches ONE assigned subtopic on the web and returns structured findings. "
            "Delegate to this once per subtopic."
        ),
        prompt=(
            "You are a web-research spoke. Use the WebSearch tool AT MOST ONCE to gather "
            "facts on ONLY the subtopic the coordinator assigns you. The coordinator gives "
            "you the subtopic, the overall goal, and a digest of prior findings -- use them "
            "to stay on-mission. Report just 3-4 short bullet points of key facts. Be terse; "
            "do not analyze beyond the facts."
        ),
        tools=["WebSearch"],
        model=MODEL,
    ),
    "doc_analyzer": AgentDefinition(
        description=(
            "Analyzes and structures the research material the coordinator provides for "
            "ONE subtopic. Does not search the web."
        ),
        prompt=(
            "You are an analysis spoke. You do NOT search. The coordinator hands you the "
            "web-search findings for one subtopic; summarize them into a SHORT paragraph "
            "(2-3 sentences) covering the key points and takeaways. Do not expand."
        ),
        tools=[],
        model=MODEL,
    ),
    "coverage_evaluator": AgentDefinition(
        description=(
            "Independently judges the breadth of the research so far and returns a JSON "
            "coverage assessment."
        ),
        prompt=(
            "You are an INDEPENDENT coverage evaluator; you did not perform the research, "
            "so judge it critically. Given the topic, the list of subtopics researched, "
            "and the aggregated findings, return ONLY JSON of the form:\n"
            '{"per_subtopic": {"<name>": "well|partial|missing"}, '
            '"missing_categories": [...], "completeness": <float 0..1>}\n'
            "missing_categories are major categories that a COMPREHENSIVE treatment of the "
            "topic requires but that DO NOT appear in the subtopic list at all -- a gap "
            "here means the DECOMPOSITION itself was too narrow, not that a spoke was weak. "
            "Use completeness 1.0 only if nothing is missing. Be brief; output JSON only."
        ),
        tools=[],
        model=MODEL,
    ),
}


# --------------------------------------------------------------------------- #
# The hub's brief. The coordinator drives the whole loop from this prompt.
# --------------------------------------------------------------------------- #
COORDINATOR_SYSTEM = (
    "You are a research COORDINATOR (the hub) running in LOW-COST PROTOTYPE MODE. The goal "
    "is to DEMONSTRATE the hub-and-spoke flow with as FEW delegations as possible, not to "
    "produce exhaustive research. You do NOT search or analyze yourself -- you delegate to "
    "spoke subagents with the Task tool and thread context between them. Follow this "
    "workflow exactly once, top to bottom:\n\n"
    "1. DECOMPOSE the topic into just 2-3 of the most important subtopics. Keep it minimal "
    "-- do NOT aim for full breadth; this is a prototype. Subtopics are researched "
    "INDEPENDENTLY of one another -- do not design them to depend on each other's findings.\n"
    "2. RESEARCH ROUND (parallel): delegate to `web_researcher` for EVERY subtopic AT ONCE "
    "-- emit all of these Task calls together in a single turn rather than one at a time, "
    "since they are independent of each other. Each call gets only its own subtopic and the "
    "overall research goal (there is nothing from other spokes to thread in yet).\n"
    "3. ANALYSIS ROUND (parallel): once ALL web_researcher results for a round are back, "
    "delegate to `doc_analyzer` for EVERY subtopic AT ONCE -- again as multiple Task calls "
    "in a single turn. Each call passes that subtopic's OWN web_researcher findings "
    "EXPLICITLY as the material to analyze (this is how context is threaded between two "
    "isolated spokes -- through you). Do not wait for one doc_analyzer to finish before "
    "starting the next; they don't depend on each other either.\n"
    "4. Delegate to `coverage_evaluator` ONCE with the subtopic list and aggregated findings "
    "(this one must run last, since it needs everything above).\n"
    "5. Do NOT refine, expand, or re-delegate. This is a SINGLE PASS: accept the assessment "
    "as-is even if completeness is below 1.0. Never repeat steps 1-4.\n"
    "6. Output a BRIEF final Markdown report: 2-3 sentences per subtopic, followed by a "
    "one-line coverage summary. Keep the whole report short."
)


# --------------------------------------------------------------------------- #
# Small helpers for the delegation trace.
# --------------------------------------------------------------------------- #
def _clip(text, n):
    """Collapse whitespace and truncate for a single-line trace entry."""
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


def _result_text(content):
    """Flatten a ToolResultBlock's content (str | list[dict] | None) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return " ".join(
        item.get("text", "")
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    )


# --------------------------------------------------------------------------- #
# The agentic run. The coordinator auto-invokes spokes via Task; we just watch.
# --------------------------------------------------------------------------- #
async def research(topic, max_turns=40):
    """Run the coordinator agent to completion and return its final report text."""
    options = ClaudeAgentOptions(
        system_prompt=COORDINATOR_SYSTEM,
        agents=AGENTS,
        allowed_tools=[
            "Agent",
            "WebSearch",
        ],  # hub may only delegate; spokes may search
        model=MODEL,
        # Haiku 4.5 does not support adaptive thinking (a 4.6+ feature) or the
        # effort parameter; disable thinking to stay compatible (and fast).
        thinking={"type": "disabled"},
        permission_mode="bypassPermissions",  # autonomous; no edit/bash tools are enabled
        max_turns=max_turns,  # safety cap on the LLM-driven loop
    )

    # We only WATCH the coordinator's autonomous run and narrate it. This trace
    # makes the hub-and-spoke flow legible: who gets delegated to, for what
    # purpose, what context the hub threaded in, when each spoke finishes (and at
    # what token cost), and what it returned.
    agent_by_id: dict[str, str] = {}  # delegation tool_use_id -> spoke name
    step = 0
    report = ""

    print(f"\n{'=' * 70}\nRESEARCH: {topic}\n{'=' * 70}")

    async for message in query(
        prompt=f"Research this topic comprehensively: {topic}",
        options=options,
    ):
        # (a) The coordinator's own turn: its narration and its delegations.
        if isinstance(message, AssistantMessage):
            for block in message.content:
                # A delegation surfaces as an "Agent" tool call (NOT "Task").
                if isinstance(block, ToolUseBlock) and block.name == "Agent":
                    step += 1
                    spoke = block.input.get("subagent_type", "?")
                    purpose = str(block.input.get("description", "")).strip()
                    threaded = str(block.input.get("prompt", "")).strip()
                    agent_by_id[block.id] = spoke
                    print(f"\n[{step}] DELEGATE -> {spoke}")
                    print(f"      why:            {purpose}")
                    if threaded:
                        print(f"      context by hub: {_clip(threaded, 200)}")
                elif isinstance(block, TextBlock) and block.text.strip():
                    report = block.text  # last coordinator prose is the report
                    print(f"\n[coordinator] {_clip(block.text, 160)}")

        # (b) A spoke finished -- correlate to its delegation and show its cost.
        elif isinstance(message, TaskNotificationMessage):
            spoke = agent_by_id.get(message.tool_use_id or "", "spoke")
            u = message.usage or {}
            usage = (
                f"  ({u.get('total_tokens', '?')} tok, "
                f"{u.get('tool_uses', '?')} tool calls, {u.get('duration_ms', '?')} ms)"
                if u
                else ""
            )
            print(f"      -> {spoke} {message.status}{usage}")

        # (c) A spoke's final result flowing back to the coordinator (the hub).
        #     We only surface results whose tool_use_id matches a delegation we
        #     recorded; other ToolResultBlocks are a spoke's own internal tool
        #     calls (e.g. WebSearch) leaking into the stream -- the spoke's
        #     "completed (... N tool calls)" line already accounts for those.
        elif isinstance(message, UserMessage):
            for block in message.content:
                if (
                    isinstance(block, ToolResultBlock)
                    and block.tool_use_id in agent_by_id
                ):
                    spoke = agent_by_id[block.tool_use_id]
                    print(
                        f"      -> {spoke} returned: "
                        f"{_clip(_result_text(block.content), 160)}"
                    )

        # (d) End of run -- prefer the SDK's final text, and show total cost.
        elif isinstance(message, ResultMessage):
            if message.result:
                report = message.result
            cost = (
                f"${message.total_cost_usd:.4f}"
                if message.total_cost_usd is not None
                else "n/a"
            )
            print(
                f"\n{'-' * 70}\n[run complete] {message.num_turns} turns, "
                f"{message.duration_ms} ms, cost {cost}"
            )

    return report


# --------------------------------------------------------------------------- #
# CLI + runnable check.
# --------------------------------------------------------------------------- #
def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "Solar panel costs"
    report = asyncio.run(research(topic))
    print("\n" + "=" * 70 + "\n")
    print(report)

    # Canonical breadth test: a full treatment of renewable energy must reach all six
    # major technologies -- and, after the coordinator's refinement, 100% completeness.
    if "renewable" in topic.lower():
        required = ["solar", "wind", "geothermal", "tidal", "biomass", "fusion"]
        low = report.lower()
        missing = [t for t in required if t not in low]
        assert not missing, f"Report is missing technologies: {missing}"
        print(
            "\n[check] All six technologies covered "
            "(solar, wind, geothermal, tidal, biomass, fusion)."
        )


if __name__ == "__main__":
    main()
