"""
TOOLS vs RESOURCES -- one real Agent SDK run, each used the way it was designed.

    RESOURCE  -- passive DATA at a URI. Read-only, no arguments, no side effects.
                 The HOST decides what to read and pastes it into the model's context.
                 The model never "calls" a resource; it finds the bytes already there.

    TOOL      -- an ACTION with a name and arguments. Runs code, may mutate state.
                 The MODEL decides when to call it and with what inputs.

One-line test:  reading state -> resource.   doing/changing state -> tool.

The demo is one flow over one tiny MCP server (this same file, run with --serve,
exposing a `notes://all` resource and an `add_note` tool over a shared notes file):

    STEP 1  HOST reads the resource `notes://all` and injects it into the prompt.
            (Host in control -- the agent is not even running yet.)
    STEP 2  AGENT runs and calls the `add_note` TOOL to append a note.
            (Model in control -- it picks the tool and writes the arguments.)
    STEP 3  HOST re-reads the resource: the new note is there. The tool changed
            state; the resource only ever observed it.

Why the server is a separate process (FastMCP over stdio) and not an in-process
`create_sdk_mcp_server`: the SDK helper takes TOOLS ONLY -- its signature is
(name, version, tools); there is no way to declare a resource on it. Resources are
a host-side concept, so they live on a full MCP server. (Claude Code can also let
the MODEL pull resources via its ListMcpResources / ReadMcpResource bridge tools,
but the canonical division of labour is the one shown here.)

Run:
    python tools_vs_resources.py            # the demo (needs ANTHROPIC_API_KEY in .env)
    python tools_vs_resources.py --serve    # internal: run as the MCP server
"""

import asyncio
import json
import sys
from pathlib import Path

# Both the server process (--serve) and the two host-side reads see this file, so the
# tool's side effect in one process is visible to the resource read in another. It sits
# next to the script (not in $TMPDIR) because MCP spawns servers with a minimal
# environment -- tempfile.gettempdir() can resolve differently in the child process.
NOTES_FILE = Path(__file__).with_name(".notes.json")


# =========================================================================== #
# THE MCP SERVER  (run with --serve; spawned over stdio, never imported)
#
# One resource + one tool over the same state. Note the shape difference:
#   - the resource is addressed by URI, takes NO arguments, only reads
#   - the tool has a name + typed argument, and WRITES
# =========================================================================== #
def run_server() -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("notes", log_level="ERROR")  # keep the demo output clean

    def load() -> list[str]:
        return json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else []

    @server.resource("notes://all")
    def all_notes() -> str:
        """The user's notes. Read-only, no arguments, no side effects."""
        return "\n".join(f"- {n}" for n in load()) or "(no notes)"

    @server.tool()
    def add_note(text: str) -> str:
        """Add a note to the user's notes list."""
        notes = load() + [text]
        NOTES_FILE.write_text(json.dumps(notes))
        return f'added "{text}" (now {len(notes)} notes)'

    server.run()  # stdio transport


# =========================================================================== #
# THE HOST  (this script): reads the resource itself, lets the agent call the tool
# =========================================================================== #
SERVER_CMD = {"type": "stdio", "command": sys.executable, "args": [str(Path(__file__).resolve()), "--serve"]}


async def host_read_resource() -> str:
    """HOST acts as an MCP client and reads the resource directly. No model involved --
    this is the defining property of a resource: the application pulls the data."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from pydantic import AnyUrl

    params = StdioServerParameters(command=SERVER_CMD["command"], args=SERVER_CMD["args"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_resources()
            print(f"  [host] server advertises: {[str(r.uri) for r in listed.resources]}")
            result = await session.read_resource(AnyUrl("notes://all"))
            return result.contents[0].text


async def agent_calls_tool(notes: str) -> None:
    """AGENT runs with the resource content already pasted into its prompt (step 1's
    output) and exactly one capability: the add_note TOOL. Watch the ToolUseBlock --
    the MODEL picks the tool and writes the arguments; we only execute."""
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        TextBlock,
        ToolUseBlock,
        query,
    )

    options = ClaudeAgentOptions(
        mcp_servers={"notes": SERVER_CMD},
        allowed_tools=["mcp__notes__add_note"],
        # Shrink the surface: no Bash/Write escape hatches, and no resource-bridge
        # tools -- the host already did the reading.
        disallowed_tools=[
            "Bash", "Read", "Write", "Edit", "Glob", "Grep", "Skill", "WebFetch",
            "WebSearch", "Task", "TodoWrite", "ListMcpResources", "ReadMcpResource",
        ],
        max_turns=4,
    )

    # The resource content arrives as plain context -- the model did not fetch it.
    prompt = (
        f"Here are my current notes:\n{notes}\n\n"
        "Add one note reminding me to water the plants, then confirm briefly."
    )

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    if block.name == "ToolSearch":  # harness plumbing, not our lesson
                        continue
                    print(f"  [agent] TOOL CALL -> {block.name}  args={block.input}")
                elif isinstance(block, TextBlock) and block.text.strip():
                    print(f"  [agent] {block.text.strip()}")
        elif isinstance(message, ResultMessage):
            cost = f"${message.total_cost_usd:.4f}" if message.total_cost_usd else "n/a"
            print(f"  [run complete] {message.num_turns} turns, cost {cost}")


async def main() -> None:
    NOTES_FILE.write_text(json.dumps(["buy milk", "call dentist"]))  # fresh start

    print("=" * 74)
    print("STEP 1 -- RESOURCE: the HOST reads notes://all (no model in the loop)")
    print("=" * 74)
    notes = await host_read_resource()
    print(f"  [host] notes://all ->\n{notes}\n")

    print("=" * 74)
    print("STEP 2 -- TOOL: the AGENT decides to call add_note (model in the loop)")
    print("=" * 74)
    await agent_calls_tool(notes)

    print()
    print("=" * 74)
    print("STEP 3 -- RESOURCE again: same URI, state has changed underneath it")
    print("=" * 74)
    print(f"  [host] notes://all ->\n{await host_read_resource()}")
    print("\nThe tool DID something (mutated state, model-invoked, took arguments).")
    print("The resource only ever OBSERVED it (host-read, no args, no side effects).")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        run_server()
    else:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).with_name(".env"), override=True)
        asyncio.run(main())
