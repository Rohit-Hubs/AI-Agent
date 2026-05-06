"""Advanced Memory Agent Graph — with CRUD tools, reflection, and conversation summarization."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import cast

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_agent.tools import MEMORY_TOOLS, TOOL_IMPLS
from memory_agent import utils
from memory_agent.context import Context
from memory_agent.state import State

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# STORE (in-memory; swap for a persistent store in production)
# ─────────────────────────────────────────────────────────────────────────────
store = InMemoryStore()


# ─────────────────────────────────────────────────────────────────────────────
# TOOL LISTS (imported from tools.py)
# ─────────────────────────────────────────────────────────────────────────────
# MEMORY_TOOLS -> @tool schema objects  -> used in llm.bind_tools()
# TOOL_IMPLS   -> plain async functions -> used in execute_memory_tools()


# -----------------------------------------------------------------------------
# HELPER: safely extract plain text from a message's content field.
# Gemini returns content as List[{'type':'text','text':'...','extras':{...}}]
# while other models return a plain str. This handles both.
# -----------------------------------------------------------------------------
def _extract_text(msg) -> str:
    """Return the text content of a LangChain message as a plain string."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text", ""))
            else:
                parts.append(str(part))
        return " ".join(parts)
    return str(content)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: format memories for the system prompt
# ─────────────────────────────────────────────────────────────────────────────
def _format_memories(memories) -> str:
    """Return a nicely formatted block of user memories for the system prompt."""
    if not memories:
        return "(No memories stored yet -- get to know the user!)"

    sorted_mems = sorted(
        memories,
        key=lambda m: m.value.get("importance", 0),
        reverse=True,
    )

    lines = []
    for mem in sorted_mems:
        v = mem.value
        lines.append(
            f"  [{v.get('category','other')}] importance={v.get('importance',5)}/10  "
            f"{v.get('content','')}  "
            f"(emotion: {v.get('emotion','neutral')})"
        )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# NODE 1: CALL MODEL
# ─────────────────────────────────────────────────────────────────────────────
async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Invoke the LLM with bound tools and relevant memories in the system prompt."""
    user_id = runtime.context.user_id
    model_name = runtime.context.model
    system_prompt_template = runtime.context.system_prompt

    # -- Retrieve top-k semantically relevant memories ----------------------
    query = " ".join(_extract_text(m) for m in state.messages[-4:])
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id),
        query=query,
        limit=10,
    )

    formatted_memories = _format_memories(memories)

    # ── Build system prompt ──────────────────────────────────────────────────
    sys_content = system_prompt_template.format(
        user_info=formatted_memories,
        time=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )

    # ── Prepend conversation summary if available ────────────────────────────
    if state.conversation_summary:
        sys_content += (
            f"\n\n📜 CONVERSATION SUMMARY (earlier turns):\n{state.conversation_summary}"
        )

    # ── Load & bind tools ────────────────────────────────────────────────────
    llm = utils.load_chat_model(model_name)
    llm_with_tools = llm.bind_tools(MEMORY_TOOLS)

    # ── Build message list (keep last 20 to avoid context bloat) ────────────
    recent_messages = state.messages[-20:]

    response = await llm_with_tools.ainvoke(
        [SystemMessage(content=sys_content), *recent_messages]
    )

    new_turn_count = (state.turn_count or 0) + 1
    return {"messages": [response], "turn_count": new_turn_count}


# ─────────────────────────────────────────────────────────────────────────────
# NODE 2: EXECUTE MEMORY TOOLS
# ─────────────────────────────────────────────────────────────────────────────
async def execute_memory_tools(state: State, runtime: Runtime[Context]) -> dict:
    """Execute all tool calls requested by the model in parallel."""
    last_msg = state.messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", [])

    if not tool_calls:
        return {}

    async def _run_tool(tc: dict) -> dict:
        impl = TOOL_IMPLS.get(tc["name"])
        if impl is None:
            return {
                "role": "tool",
                "content": f"❌ Unknown tool: {tc['name']}",
                "tool_call_id": tc["id"],
            }
        # Call the impl function directly — it accepts store + user_id
        result = await impl(
            **tc["args"],
            user_id=runtime.context.user_id,
            store=cast(BaseStore, runtime.store),
        )
        return {
            "role": "tool",
            "content": str(result),
            "tool_call_id": tc["id"],
        }

    results = await asyncio.gather(*[_run_tool(tc) for tc in tool_calls])

    # Track how many upsert calls happened (rough memory count)
    upsert_calls = sum(1 for tc in tool_calls if tc["name"] == "upsert_memory")
    return {
        "messages": list(results),
        "memory_count": (state.memory_count or 0) + upsert_calls,
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3: SUMMARIZE CONVERSATION (triggered every 15 turns)
# ─────────────────────────────────────────────────────────────────────────────
SUMMARIZE_EVERY_N_TURNS = 15


async def maybe_summarize(state: State, runtime: Runtime[Context]) -> dict:
    """Optionally summarize old conversation turns to keep context manageable."""
    if (state.turn_count or 0) % SUMMARIZE_EVERY_N_TURNS != 0:
        return {}

    # Only summarize if there are enough messages
    if len(state.messages) < 10:
        return {}

    llm = utils.load_chat_model(runtime.context.model)

    # Summarize messages beyond the most recent 10
    to_summarize = state.messages[:-10]
    conversation_text = "\n".join(
        f"{m.type.upper()}: {_extract_text(m)}"
        for m in to_summarize
        if hasattr(m, "type")
    )

    summary_prompt = (
        "You are summarizing a conversation between a user and an AI memory assistant. "
        "Create a concise, structured summary that captures:\n"
        "- Key topics discussed\n"
        "- Important facts the user shared\n"
        "- Any decisions or action items\n\n"
        f"Conversation:\n{conversation_text}\n\n"
        "Provide a brief summary (5-10 bullet points max):"
    )

    response = await llm.ainvoke([HumanMessage(content=summary_prompt)])
    summary = _extract_text(response)
    logger.info("Generated conversation summary (%d chars)", len(summary))

    return {"conversation_summary": summary}


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def route_after_model(state: State) -> str:
    """Route to tool execution if the model made tool calls, else end."""
    last_msg = state.messages[-1]
    if getattr(last_msg, "tool_calls", None):
        return "execute_memory_tools"
    return "maybe_summarize"


def route_after_summarize(state: State) -> str:
    """Always end after optional summarization."""
    return END


# ─────────────────────────────────────────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────────────────────────────────────────
builder = StateGraph(State, context_schema=Context)

builder.add_node("call_model", call_model)
builder.add_node("execute_memory_tools", execute_memory_tools)
builder.add_node("maybe_summarize", maybe_summarize)

builder.add_edge("__start__", "call_model")
builder.add_conditional_edges(
    "call_model",
    route_after_model,
    ["execute_memory_tools", "maybe_summarize"],
)
builder.add_edge("execute_memory_tools", "call_model")   # re-invoke model after tool results
builder.add_conditional_edges(
    "maybe_summarize",
    route_after_summarize,
    [END],
)

# ─────────────────────────────────────────────────────────────────────────────
# COMPILE
# ─────────────────────────────────────────────────────────────────────────────
graph = builder.compile(store=store)
graph.name = "MemoryAgent"