"""Advanced interactive CLI runner for the Memory Agent."""

import asyncio
import sys

# Force UTF-8 output so emoji display correctly on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv()

from memory_agent.graph import graph  # noqa: E402
from memory_agent.context import Context  # noqa: E402
from memory_agent.state import State  # noqa: E402

BANNER = """
+==============================================================+
|        [MNEMORA] Advanced AI Memory Agent                    |
|           Powered by LangGraph + Gemini 2.5                  |
+==============================================================+
|  Commands:                                                   |
|    /memories  -- list all stored memories                    |
|    /clear     -- start a new conversation thread             |
|    /user <id> -- switch to a different user profile          |
|    /quit      -- exit                                        |
+==============================================================+
"""


async def chat_loop(user_id: str = "rohith") -> None:
    """Run an interactive multi-turn chat loop."""
    print(BANNER)
    print(f"  Active user: {user_id}\n")

    state = State(messages=[])
    context = Context(user_id=user_id)
    turn = 0

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! Your memories have been saved.")
            break

        if not user_input:
            continue

        if user_input.lower() == "/quit":
            print("\nGoodbye! Your memories have been saved.")
            break

        if user_input.lower() == "/memories":
            await _show_memories(context)
            continue

        if user_input.lower() == "/clear":
            state = State(messages=[])
            turn = 0
            print("\n[OK] Conversation cleared. Starting fresh!\n")
            continue

        if user_input.lower().startswith("/user "):
            new_id = user_input[6:].strip()
            if new_id:
                user_id = new_id
                context = Context(user_id=user_id)
                state = State(messages=[])
                turn = 0
                print(f"\n[OK] Switched to user: {user_id}\n")
            continue

        state.messages.append({"role": "user", "content": user_input})

        print("\nMnemora > ", end="", flush=True)
        try:
            result = await graph.ainvoke(state, context=context)
        except Exception as exc:
            print(f"\n[ERROR] {exc}")
            continue

        state = State(
            messages=result.get("messages", state.messages),
            conversation_summary=result.get("conversation_summary", state.conversation_summary),
            turn_count=result.get("turn_count", state.turn_count),
            memory_count=result.get("memory_count", state.memory_count),
        )

        last_ai = None
        for msg in reversed(state.messages):
            if getattr(msg, "type", None) == "ai" and not getattr(msg, "tool_calls", None):
                last_ai = msg
                break

        if last_ai:
            content = getattr(last_ai, "content", "")
            if isinstance(content, list):
                text = " ".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
            else:
                text = str(content)
            print(text)
        else:
            print("(no reply)")

        turn += 1
        if turn % 5 == 0:
            print(f"\n  [Stats] Memories: {state.memory_count} | Turn: {turn}\n")
        else:
            print()


async def _show_memories(context: Context) -> None:
    """Print all stored memories for the current user."""
    from memory_agent.graph import store as agent_store

    results = await agent_store.asearch(("memories", context.user_id), query="", limit=50)

    if not results:
        print("\n[INFO] No memories stored yet.\n")
        return

    sorted_mems = sorted(results, key=lambda m: m.value.get("importance", 0), reverse=True)

    sep = "-" * 62
    print(f"\n{sep}")
    print(f"  Memories for '{context.user_id}'  ({len(sorted_mems)} total)")
    print(sep)
    for mem in sorted_mems:
        v = mem.value
        print(f"  [{v.get('category','other')}] importance={v.get('importance','?')}/10  {v.get('content','')}")
        print(f"     Context : {v.get('context','')}")
        print(f"     Emotion : {v.get('emotion','neutral')}  |  id: {v.get('memory_id','?')}")
        print()
    print(f"{sep}\n")


if __name__ == "__main__":
    uid = sys.argv[1] if len(sys.argv) > 1 else "rohith"
    asyncio.run(chat_loop(user_id=uid))