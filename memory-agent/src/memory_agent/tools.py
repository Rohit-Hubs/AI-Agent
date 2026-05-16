"""Define the agent's tools — advanced memory CRUD + search.

Architecture:
    - @tool functions   → schema only (what Gemini sees via bind_tools)
    - _impl functions   → actual logic (called by graph with injected store/user_id)
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

from langchain_core.tools import tool
from langgraph.store.base import BaseStore
from langchain_community.tools.tavily_search import TavilySearchResults


# ═════════════════════════════════════════════════════════════════
# LAYER 1 — @tool SCHEMA DEFINITIONS  (LLM-visible, no store/user_id)
# ═════════════════════════════════════════════════════════════════

@tool
def upsert_memory(
    content: str,
    context: str,
    category: str = "other",
    importance: int = 5,
    emotion: str = "neutral",
    memory_id: Optional[str] = None,
) -> str:
    """Create or update a long-term memory about the user.

    Call this whenever the user reveals something important, personal,
    or worth remembering across conversations.

    If a memory conflicts with an existing one, UPDATE it by passing in
    the memory_id — do NOT create duplicates.

    Args:
        content: The main content of the memory.
            Example: "User's name is Rohith, he is 22 years old."
        context: Why this memory is relevant / what triggered it.
            Example: "Mentioned while introducing himself."
        category: Type of memory — personal, preference, goal, habit,
            health, work, relationship, event, fact, other.
        importance: Importance score 1 (trivial) to 10 (critical).
            Use higher values for goals, health issues, strong preferences.
        emotion: Emotional tone when the memory was formed.
            E.g. "excited", "frustrated", "neutral", "happy", "sad".
        memory_id: ONLY supply when UPDATING an existing memory.
    """
    # Body never runs — graph calls _upsert_memory_impl directly
    raise NotImplementedError


@tool
def delete_memory(memory_id: str, reason: str) -> str:
    """Delete an outdated or incorrect memory.

    Use this when the user corrects a fact or a memory is no longer
    relevant (e.g. a goal that was achieved or abandoned).

    Args:
        memory_id: The UUID of the memory to delete.
        reason: Brief explanation of why this memory is being removed.
    """
    raise NotImplementedError


@tool
def search_memories(query: str, limit: int = 8) -> str:
    """Semantically search through stored memories.

    Use this to look up specific facts before answering questions about
    the user, or to check for duplicates before saving a new memory.

    Args:
        query: Natural-language description of what to search for.
        limit: Maximum number of memories to return (default 8).
    """
    raise NotImplementedError


@tool
def get_all_memories() -> str:
    """Retrieve all stored memories for the current user, sorted by importance.

    Use this when the user asks 'what do you know about me?' or at the
    start of a session to get a full picture of the user.
    """
    raise NotImplementedError


@tool
def web_search(query: str) -> str:
    """Search the web for real-time information, news, or facts.

    Use this when you don't know the answer to a question or need
    up-to-date information that isn't in your memory.

    Args:
        query: The search query.
    """
    raise NotImplementedError


# Public list for bind_tools — these contain valid JSON schemas
MEMORY_TOOLS = [upsert_memory, delete_memory, search_memories, get_all_memories, web_search]


# ═════════════════════════════════════════════════════════════════
# LAYER 2 — IMPLEMENTATION FUNCTIONS  (called by graph with store/user_id)
# ═════════════════════════════════════════════════════════════════

async def _upsert_memory_impl(
    content: str,
    context: str,
    category: str = "other",
    importance: int = 5,
    emotion: str = "neutral",
    memory_id: Optional[str] = None,
    *,
    user_id: str,
    store: BaseStore,
) -> str:
    """Persist a memory to the store."""
    mem_id = memory_id or str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    await store.aput(
        ("memories", user_id),
        key=str(mem_id),
        value={
            "content": content,
            "context": context,
            "category": category,
            "importance": importance,
            "emotion": emotion,
            "created_at": now,
            "updated_at": now,
            "memory_id": str(mem_id),
        },
    )
    return (
        f"✅ Memory saved [id={mem_id}] "
        f"[category={category}] [importance={importance}/10]"
    )


async def _delete_memory_impl(
    memory_id: str,
    reason: str,
    *,
    user_id: str,
    store: BaseStore,
) -> str:
    """Remove a memory from the store."""
    await store.adelete(("memories", user_id), key=memory_id)
    return f"🗑️ Memory {memory_id} deleted. Reason: {reason}"


async def _search_memories_impl(
    query: str,
    limit: int = 8,
    *,
    user_id: str,
    store: BaseStore,
) -> str:
    """Semantic search over stored memories."""
    results = await store.asearch(
        ("memories", user_id),
        query=query,
        limit=limit,
    )
    if not results:
        return "No matching memories found."

    lines = [f"Found {len(results)} memories:\n"]
    for mem in results:
        v = mem.value
        lines.append(
            f"• [{v.get('category', '?')}] (importance={v.get('importance', '?')}/10) "
            f"id={v.get('memory_id', '?')}\n"
            f"  Content : {v.get('content', '')}\n"
            f"  Context : {v.get('context', '')}\n"
            f"  Emotion : {v.get('emotion', 'neutral')}\n"
        )
    return "\n".join(lines)


async def _get_all_memories_impl(
    *,
    user_id: str,
    store: BaseStore,
) -> str:
    """Fetch all memories sorted by importance."""
    results = await store.asearch(("memories", user_id), query="", limit=50)
    if not results:
        return "No memories stored yet."

    sorted_mems = sorted(
        results,
        key=lambda m: m.value.get("importance", 0),
        reverse=True,
    )
    lines = [f"📚 {len(sorted_mems)} memories found:\n"]
    for mem in sorted_mems:
        v = mem.value
        lines.append(
            f"• [{v.get('category', '?')}] ⭐{v.get('importance', '?')}/10 "
            f"| {v.get('content', '')} "
            f"(id={v.get('memory_id', '?')})"
        )
    return "\n".join(lines)


async def _web_search_impl(
    query: str,
    *,
    user_id: str,
    store: BaseStore,
) -> str:
    """Search the web using Tavily."""
    search = TavilySearchResults(max_results=5)
    try:
        results = await search.ainvoke(query)
        if isinstance(results, list):
            formatted = "\n\n".join(
                f"Source: {r.get('url', 'N/A')}\nContent: {r.get('content', '')}"
                for r in results
            )
            return f"Web Search Results for '{query}':\n\n{formatted}"
        return str(results)
    except Exception as e:
        return f"❌ Search failed: {e}"


# Graph-internal dispatch map: tool_name → impl function
TOOL_IMPLS = {
    "upsert_memory":   _upsert_memory_impl,
    "delete_memory":   _delete_memory_impl,
    "search_memories": _search_memories_impl,
    "get_all_memories": _get_all_memories_impl,
    "web_search":      _web_search_impl,
}
