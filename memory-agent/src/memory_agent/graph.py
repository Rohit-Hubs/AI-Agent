"""Advanced Memory Agent Graph — with CRUD tools, reflection, and conversation summarization."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import cast, List, Union

from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage, ToolMessage, AIMessage
import json
import os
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
# STORE (Persistent JSON Store)
# ─────────────────────────────────────────────────────────────────────────────
MEMORIES_FILE = "memories.json"

class PersistentStore(InMemoryStore):
    def save(self):
        """Save all memories to a JSON file."""
        data = {}
        storage = getattr(self, "_data", {})
        for namespace, keys in storage.items():
            ns_str = ":".join(namespace)
            data[ns_str] = {k: v.value for k, v in keys.items()}
        with open(MEMORIES_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self):
        """Load memories from a JSON file."""
        if not os.path.exists(MEMORIES_FILE):
            return
        try:
            with open(MEMORIES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for ns_str, items in data.items():
                namespace = tuple(ns_str.split(":"))
                for k, v in items.items():
                    self.put(namespace, k, v)
        except Exception as e:
            logger.error(f"Failed to load memories: {e}")

store = PersistentStore()
store.load()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _extract_text(msg) -> str:
    """Return the text content of a LangChain message or dict as a plain string."""
    if isinstance(msg, dict):
        return str(msg.get("content", ""))
    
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
    """Invoke the LLM with bound tools, relevant memories, and mood awareness."""
    user_id = runtime.context.user_id
    model_name = runtime.context.model
    system_prompt_template = runtime.context.system_prompt

    query = " ".join(_extract_text(m) for m in state.messages[-4:])
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id),
        query=query,
        limit=10,
    )

    formatted_memories = _format_memories(memories)

    sys_content = system_prompt_template.format(
        user_info=formatted_memories,
        time=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    
    sys_content += f"\n\n🎭 USER MOOD: {state.mood}\n"
    if state.mood == "frustrated":
        sys_content += "The user seems frustrated. Be extra helpful, patient, and empathetic."
    elif state.mood == "happy":
        sys_content += "The user is in a good mood! Match their energy and be friendly."
    elif state.mood == "focused":
        sys_content += "The user is focused. Keep your answers concise and efficient."

    if state.conversation_summary:
        sys_content += f"\n\n📜 SUMMARY:\n{state.conversation_summary}"

    llm = utils.load_chat_model(model_name)
    llm_with_tools = llm.bind_tools(MEMORY_TOOLS)

    # ── Filter and convert messages for Gemini ───────────────────────────────
    # Gemini requires strict alternating user/assistant roles.
    # It also hates internal reflection prompts in the middle of history.
    processed_messages = []
    for m in state.messages[-15:]:
        # 1. Skip internal reflection artifacts
        txt = _extract_text(m)
        if "memory reflection agent" in txt or "MOOD:" in txt:
            continue
            
        # 2. Skip tool messages that are orphans (if any)
        if isinstance(m, ToolMessage):
            # Only keep if preceded by an AIMessage with tool_calls
            if not processed_messages or not getattr(processed_messages[-1], "tool_calls", None):
                continue

        # 3. Handle content and roles
        content = txt.strip()
        if not content:
            content = " " # Minimal content to satisfy Gemini
            
        if isinstance(m, HumanMessage):
            # Don't add consecutive HumanMessages
            if processed_messages and isinstance(processed_messages[-1], HumanMessage):
                processed_messages[-1].content += f"\n\n{content}"
            else:
                processed_messages.append(HumanMessage(content=content))
        elif isinstance(m, (AIMessage, ToolMessage)):
            # AIMessages and ToolMessages are fine in sequence if they follow the tool_call pattern
            processed_messages.append(m)
        elif isinstance(m, dict):
            if m.get("role") == "user":
                if processed_messages and isinstance(processed_messages[-1], HumanMessage):
                    processed_messages[-1].content += f"\n\n{content}"
                else:
                    processed_messages.append(HumanMessage(content=content))
            else:
                processed_messages.append(AIMessage(content=content))

    response = await llm_with_tools.ainvoke(
        [SystemMessage(content=sys_content or "You are Mnemora."), *processed_messages]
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
            return ToolMessage(
                content=f"❌ Unknown tool: {tc['name']}",
                tool_call_id=tc["id"],
            )
        result = await impl(
            **tc["args"],
            user_id=runtime.context.user_id,
            store=cast(BaseStore, runtime.store),
        )
        content = str(result).strip() if result else "Success"
        if not content:
            content = "Success"
        return ToolMessage(
            content=content,
            tool_call_id=tc["id"],
        )

    results = await asyncio.gather(*[_run_tool(tc) for tc in tool_calls])

    # Save store to disk
    store_obj = cast(PersistentStore, runtime.store)
    store_obj.save()

    upsert_calls = sum(1 for tc in tool_calls if tc["name"] == "upsert_memory")
    return {
        "messages": list(results),
        "memory_count": (state.memory_count or 0) + upsert_calls,
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3: REFLECT (Automatic Memory Management + Mood Tracking)
# ─────────────────────────────────────────────────────────────────────────────

REFLECT_EVERY_N_TURNS = 1

async def reflect(state: State, runtime: Runtime[Context]) -> dict:
    """Analyze the conversation for new memories and update the user's mood."""
    last_msg = state.messages[-1]
    # Don't reflect if the last message was a tool call
    if getattr(last_msg, "tool_calls", None):
        return {}

    # Quota optimization: Only reflect every N turns
    if (state.turn_count or 0) % REFLECT_EVERY_N_TURNS != 0:
        return {}

    llm = utils.load_chat_model(runtime.context.model)
    llm_with_tools = llm.bind_tools(MEMORY_TOOLS)

    # Filter history for reflection to be concise
    history = []
    for m in state.messages[-6:]:
        if not isinstance(m, (ToolMessage)): # Skip tool results in prompt text
            history.append(f"{getattr(m, 'type', 'msg')}: {_extract_text(m)}")

    reflection_prompt = (
        "You are a memory reflection agent. Analyze the recent conversation and determine:\n"
        "1. New information to remember (use 'upsert_memory').\n"
        "2. Memories to update/delete (use 'delete_memory').\n"
        "3. User's current mood.\n\n"
        "Recent Conversation:\n"
        + "\n".join(history)
        + "\n\nReply with tool calls if needed. ALWAYS end with 'MOOD: <mood>'.\n"
        "Moods: happy, frustrated, sad, curious, neutral, focused."
    )

    response = await llm_with_tools.ainvoke([HumanMessage(content=reflection_prompt)])
    content = _extract_text(response)
    
    new_mood = state.mood
    if "MOOD:" in content:
        try:
            new_mood = content.split("MOOD:")[-1].strip().split()[0].lower().strip(".,!")
        except Exception:
            pass

    if getattr(response, "tool_calls", None):
        return {"messages": [response], "mood": new_mood}

    return {"mood": new_mood}


# ─────────────────────────────────────────────────────────────────────────────
# NODE 4: SUMMARIZE
# ─────────────────────────────────────────────────────────────────────────────

SUMMARIZE_EVERY_N_TURNS = 15

async def maybe_summarize(state: State, runtime: Runtime[Context]) -> dict:
    if (state.turn_count or 0) % SUMMARIZE_EVERY_N_TURNS != 0 or len(state.messages) < 10:
        return {}

    llm = utils.load_chat_model(runtime.context.model)
    to_summarize = state.messages[:-10]
    conversation_text = "\n".join(f"{getattr(m, 'type', 'msg').upper()}: {_extract_text(m)}" for m in to_summarize)

    summary_prompt = f"Summarize this conversation concisely in 5 bullet points:\n\n{conversation_text}"
    response = await llm.ainvoke([HumanMessage(content=summary_prompt)])
    return {"conversation_summary": _extract_text(response)}


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────────────────────────────────────

def route_after_model(state: State) -> str:
    last_msg = state.messages[-1]
    if getattr(last_msg, "tool_calls", None):
        return "execute_memory_tools"
    return "reflect"

def route_after_reflect(state: State) -> str:
    last_msg = state.messages[-1]
    if getattr(last_msg, "tool_calls", None):
        return "execute_memory_tools"
    return "call_model"

# ─────────────────────────────────────────────────────────────────────────────
# GRAPH
# ─────────────────────────────────────────────────────────────────────────────

builder = StateGraph(State, context_schema=Context)
builder.add_node("call_model", call_model)
builder.add_node("execute_memory_tools", execute_memory_tools)
builder.add_node("maybe_summarize", maybe_summarize)
builder.add_node("reflect", reflect)

builder.add_edge("__start__", "reflect")
builder.add_conditional_edges("reflect", route_after_reflect, ["execute_memory_tools", "call_model"])
builder.add_edge("execute_memory_tools", "call_model")
builder.add_conditional_edges("call_model", route_after_model, ["execute_memory_tools", "maybe_summarize"])
builder.add_edge("maybe_summarize", END)

graph = builder.compile(store=store)
graph.name = "MnemoraAgent"