"""MCP server: plug Mnemo into Claude Desktop, Cursor, or any MCP client as long-term memory.

    mnemo-mcp            # stdio transport

Note: stdout is the MCP channel, so nothing in here may print().
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from mnemo.memory import Memory

mcp = MCPServer(
    "mnemo",
    instructions="Long-term memory about the user. Call `recall` before answering questions that "
    "may depend on the user; call `remember` when they share lasting facts or preferences.",
)


@lru_cache(maxsize=1)
def _memory() -> Memory:
    return Memory.from_settings()


@mcp.tool()
def remember(content: str, user_id: str = "default") -> list[dict]:
    """Learn durable facts about the user from a message or short conversation excerpt.

    Call this when the user shares something worth remembering long-term (name, preferences,
    projects, constraints, changes to earlier facts). Existing memories are updated or deleted
    automatically when the new information contradicts them. Returns the changes made.
    """
    return [e.to_dict() for e in _memory().add(content, user_id)]


@mcp.tool()
def recall(query: str, user_id: str = "default", limit: int = 5) -> list[dict]:
    """Search the user's long-term memories relevant to `query`. Call before answering
    questions that may depend on who the user is or what they told you before."""
    return [r.to_dict() for r in _memory().search(query, user_id, limit)]


@mcp.tool()
def list_memories(user_id: str = "default") -> list[dict]:
    """List every stored memory for a user."""
    return [r.to_dict() for r in _memory().get_all(user_id)]


@mcp.tool()
def forget(memory_id: str) -> bool:
    """Delete one memory by its id (from recall or list_memories)."""
    return _memory().delete(memory_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
