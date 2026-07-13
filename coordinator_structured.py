"""
Context passing with STRUCTURED METADATA -- a hub-and-spoke coordinator on the Claude Agent SDK.

This is the sibling of `coordinator.py`. That one demonstrates decomposition + coverage. THIS
one demonstrates the thing that decides whether a downstream agent can *cite its sources*:

  Every research result is a structured `Finding` record that SEPARATES the content (the
  `claim`) from its source ATTRIBUTION (source_url / document_name / page_number / confidence
  / retrieved_by). The coordinator's job is to forward those full records -- metadata intact
  -- to a synthesis spoke. If it strips the metadata down to bare claim text, the synthesis
  agent physically cannot attribute anything, and you get unsourced claims. That failure is
  the coordinator's, not the synthesis prompt's.

Flow (single pass, hub-and-spoke, only the coordinator holds the `Agent` tool):

  1. coordinator picks ONE subtopic + names the one available document.
  2. RESEARCH ROUND (parallel, one turn): `web_researcher` (WebSearch) and `doc_analyzer`
     (reads the inline document text) run AT ONCE -- they are independent.
  3. SYNTHESIS: coordinator hands BOTH complete Finding arrays -- verbatim, all metadata --
     to `synthesis_agent`, which writes a report where every claim carries an inline citation.
  4. VERIFY: an INDEPENDENT `attribution_verifier` re-reads the report alone and returns JSON
     flagging any orphaned (uncited) claim.

Deliberately token-frugal: Haiku, thinking disabled, one subtopic, one 3-page doc, 2-3
findings per spoke, single pass. It is a learning POC, not an exhaustive research tool.

Run:  python coordinator_structured.py "electric vehicles"
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import TypedDict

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

# Load ANTHROPIC_API_KEY from the .env next to this file (see coordinator.py for why
# override=True matters -- stale keys injected by some launchers).
load_dotenv(Path(__file__).with_name(".env"), override=True)

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit(
        "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key "
        "(or export ANTHROPIC_API_KEY)."
    )

# claude-haiku-4-5: fastest / cheapest tier; used for the coordinator and every spoke.
MODEL = "claude-haiku-4-5"


# --------------------------------------------------------------------------- #
# The structured record every research spoke returns. The whole point of this
# demo: CONTENT (claim, analysis) is kept SEPARATE from ATTRIBUTION METADATA
# (source_url ... retrieved_by). A web finding fills the URL half; a document
# finding fills the page half; the other half stays null. This TypedDict is the
# reference shape; the same schema is embedded as text in each spoke's prompt so
# the model emits exactly these keys.
# --------------------------------------------------------------------------- #
class Finding(TypedDict):
    claim: str  # the factual statement                       (content)
    analysis: str | None  # optional interpretation, doc agent only    (content)
    source_url: str | None  # web agent fills this                        (metadata)
    source_title: str | None  # web agent: page/result title               (metadata)
    document_name: str | None  # doc agent fills this                       (metadata)
    page_number: int | None  # doc agent fills this                       (metadata)
    confidence: float  # 0.0-1.0                                     (metadata)
    retrieved_by: str  # "web_researcher" | "doc_analyzer"          (metadata)


# The JSON contract, shared verbatim by both research spokes so their outputs are
# uniform and mergeable. Kept terse on purpose (token budget).
FINDING_SCHEMA = (
    "Return ONLY a JSON array (no prose) of 2-3 objects, each EXACTLY:\n"
    '{"claim": str, "analysis": str|null, "source_url": str|null, '
    '"source_title": str|null, "document_name": str|null, "page_number": int|null, '
    '"confidence": float 0..1, "retrieved_by": str}\n'
    "Fill the metadata fields your role owns; leave the others null. Never invent a field."
)


# --------------------------------------------------------------------------- #
# The "documents" -- inline text, no files. Page markers let the analysis spoke
# cite a real page_number. One short doc, three pages, to keep the run cheap.
# --------------------------------------------------------------------------- #
DOCUMENTS: dict[str, str] = {
    "ev_market_brief_2025.md": (
        "--- Page 1 ---\n"
        "Global EV sales reached roughly 17 million units in 2024, about one in five new "
        "cars sold worldwide. China accounts for nearly two-thirds of that volume.\n"
        "--- Page 2 ---\n"
        "Battery pack prices fell below USD 100 per kWh at the cell level in 2024, the "
        "threshold widely cited for cost parity with internal-combustion vehicles.\n"
        "--- Page 3 ---\n"
        "Public fast-charging points passed 1.3 million globally, but rural coverage remains "
        "the primary bottleneck to adoption outside major metro corridors.\n"
    ),
}


# --------------------------------------------------------------------------- #
# The spokes. Each is an isolated subagent the coordinator delegates to via Agent.
# --------------------------------------------------------------------------- #
AGENTS = {
    "web_researcher": AgentDefinition(
        description=(
            "Researches ONE assigned subtopic on the web and returns structured Findings "
            "WITH source URLs and titles. Delegate once per subtopic."
        ),
        prompt=(
            "You are a web-research spoke. Use the WebSearch tool AT MOST ONCE on ONLY the "
            "subtopic the coordinator assigns you. For each fact, record the source_url and "
            "source_title it came from; set retrieved_by='web_researcher'; leave "
            "document_name and page_number null. Be terse; do not analyze beyond the facts.\n\n"
            + FINDING_SCHEMA
        ),
        tools=["WebSearch"],
        model=MODEL,
    ),
    "doc_analyzer": AgentDefinition(
        description=(
            "Analyzes the document TEXT the coordinator provides and returns structured "
            "Findings WITH document_name and page_number. Does not search the web."
        ),
        prompt=(
            "You are a document-analysis spoke. You do NOT search. The coordinator pastes one "
            "document's text into your prompt, delimited by '--- Page N ---' markers. Extract "
            "2-3 key facts. For each, set document_name to the file the coordinator names, set "
            "page_number to the EXACT page whose marker the fact appears under, put a short "
            "interpretation in analysis, set retrieved_by='doc_analyzer', and leave source_url "
            "and source_title null. Be terse.\n\n" + FINDING_SCHEMA
        ),
        tools=[],
        model=MODEL,
    ),
    "synthesis_agent": AgentDefinition(
        description=(
            "Synthesizes the structured Findings from ALL research spokes into a short cited "
            "report. Receives the complete Finding records and must attribute every claim."
        ),
        prompt=(
            "You are the synthesis spoke. The coordinator gives you the COMPLETE Finding "
            "records (JSON) from every research spoke, with all metadata intact. Write a SHORT "
            "Markdown report -- roughly one sentence per finding. HARD RULE: every factual "
            "sentence MUST end with an inline citation built from that finding's OWN metadata:\n"
            "  - web finding  -> [<source_title> - <source_url>]\n"
            "  - document finding -> [<document_name> p.<page_number>]\n"
            "Never state a fact you cannot cite. Never invent, merge, or drop a URL, title, "
            "document name, or page number. If a metadata field you need is missing, say so "
            "explicitly rather than fabricating it."
        ),
        tools=[],
        model=MODEL,
    ),
    "attribution_verifier": AgentDefinition(
        description=(
            "Independently checks that every claim in the synthesis report carries a citation. "
            "Returns a JSON attribution assessment."
        ),
        prompt=(
            "You are an INDEPENDENT attribution verifier. You did not do the research or the "
            "synthesis. Given ONLY the synthesis report text, re-derive attribution yourself: "
            "a claim is attributed only if it ends with an inline citation containing a URL or "
            "a document name + page number. Return ONLY JSON:\n"
            '{"orphaned_claims": [<the exact claim sentences that lack a citation>], '
            '"all_attributed": <true iff orphaned_claims is empty>, '
            '"citation_count": <int number of cited claims>}\n'
            "Output JSON only, no prose."
        ),
        tools=[],
        model=MODEL,
    ),
}


# --------------------------------------------------------------------------- #
# The hub's brief. The coordinator drives the whole loop from this prompt.
# --------------------------------------------------------------------------- #
def _coordinator_system(doc_name: str, doc_text: str) -> str:
    return (
        "You are a research COORDINATOR (the hub) running in LOW-COST PROTOTYPE MODE. Demonstrate "
        "the hub-and-spoke flow with as FEW delegations as possible. You do NOT search or analyze "
        "yourself -- you delegate to spoke subagents with the Agent tool and thread context between "
        "them. Follow this workflow exactly once, top to bottom:\n\n"
        "1. Pick ONE narrow, self-contained subtopic of the topic. Do not expand.\n"
        "2. RESEARCH ROUND (parallel): in a SINGLE turn, emit BOTH of these Agent calls AT ONCE, "
        "because they are independent -- do not wait for one before starting the other:\n"
        f"   - `web_researcher`: give it the subtopic and overall goal.\n"
        f"   - `doc_analyzer`: give it the subtopic, the overall goal, the document NAME "
        f"'{doc_name}', and the full document text below to analyze:\n"
        f"-----BEGIN {doc_name}-----\n{doc_text}-----END {doc_name}-----\n"
        "3. SYNTHESIS: once BOTH research spokes have returned, delegate to `synthesis_agent`. "
        "Paste the COMPLETE Finding JSON arrays from BOTH spokes into its prompt, VERBATIM, with "
        "EVERY metadata field (source_url, source_title, document_name, page_number, confidence, "
        "retrieved_by) intact. CRITICAL: do NOT strip metadata and do NOT paraphrase findings into "
        "bare claim text -- if you drop the metadata, the synthesis agent cannot cite anything and "
        "the run fails. Forward the full structured records.\n"
        "4. VERIFY: delegate to `attribution_verifier` ONCE, passing the synthesis report text.\n"
        "5. Output the synthesis_agent's cited report as your final message. This is a SINGLE "
        "PASS: never repeat steps, refine, or re-delegate."
    )


# --------------------------------------------------------------------------- #
# Small helpers for the delegation trace (shared shape with coordinator.py).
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
# The agentic run. The coordinator auto-invokes spokes via Agent; we just watch.
# --------------------------------------------------------------------------- #
async def research(topic, max_turns=12):
    """Run the coordinator agent to completion and return its final report text."""
    doc_name, doc_text = next(iter(DOCUMENTS.items()))  # the one available document

    options = ClaudeAgentOptions(
        system_prompt=_coordinator_system(doc_name, doc_text),
        agents=AGENTS,
        allowed_tools=[
            "Agent",
            "WebSearch",
        ],  # hub may only delegate; the web spoke may search
        model=MODEL,
        # Haiku 4.5 does not support adaptive thinking; disable to stay compatible (and fast).
        thinking={"type": "disabled"},
        permission_mode="bypassPermissions",  # autonomous; no edit/bash tools are enabled
        max_turns=max_turns,  # safety cap; the flow is ~4 delegations
    )

    # We WATCH the coordinator's run and narrate it. The `context by hub:` line is the star of
    # this demo -- for the synthesis delegation it shows the FULL Finding records (with all
    # metadata) being threaded through the hub. If citations later go missing, this line is
    # where you check whether the metadata actually survived the hop.
    agent_by_id: dict[str, str] = {}  # delegation tool_use_id -> spoke name
    step = 0
    report = ""

    print(f"\n{'=' * 70}\nRESEARCH (structured metadata): {topic}\n{'=' * 70}")

    async for message in query(
        prompt=f"Research this topic and produce a fully cited brief: {topic}",
        options=options,
    ):
        # (a) The coordinator's own turn: its narration and its delegations.
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock) and block.name == "Agent":
                    step += 1
                    spoke = block.input.get("subagent_type", "?")
                    purpose = str(block.input.get("description", "")).strip()
                    threaded = str(block.input.get("prompt", "")).strip()
                    agent_by_id[block.id] = spoke
                    print(f"\n[{step}] DELEGATE -> {spoke}")
                    print(f"      why:            {purpose}")
                    if threaded:
                        print(f"      context by hub: {_clip(threaded, 240)}")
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

        # (c) A spoke's final result flowing back to the hub.
        elif isinstance(message, UserMessage):
            for block in message.content:
                if (
                    isinstance(block, ToolResultBlock)
                    and block.tool_use_id in agent_by_id
                ):
                    spoke = agent_by_id[block.tool_use_id]
                    print(
                        f"      -> {spoke} returned: "
                        f"{_clip(_result_text(block.content), 200)}"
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
    topic = sys.argv[1] if len(sys.argv) > 1 else "electric vehicles"
    report = asyncio.run(research(topic))
    print("\n" + "=" * 70 + "\n")
    print(report)
    # No Python assertion here by design: the independent `attribution_verifier` subagent is
    # the check. Read its JSON in the trace above -- all_attributed=true with an empty
    # orphaned_claims list means the coordinator forwarded the metadata intact.


if __name__ == "__main__":
    main()
