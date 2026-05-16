"""Advanced interactive CLI runner for the Memory Agent with Rich UI."""

import asyncio
import sys
import os

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich.markdown import Markdown
from rich.theme import Theme

# Force UTF-8 output so emoji display correctly on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

from memory_agent.graph import graph
from memory_agent.context import Context
from memory_agent.state import State
from langchain_core.messages import HumanMessage

# Monkey-patch aiohttp to fix a known bug in some library versions 
# where they try to access ClientConnectorDNSError which might be missing.
import aiohttp
if not hasattr(aiohttp, "ClientConnectorDNSError"):
    class ClientConnectorDNSError(aiohttp.ClientConnectorError):
        pass
    aiohttp.ClientConnectorDNSError = ClientConnectorDNSError

custom_theme = Theme({
    "info": "dim cyan",
    "warning": "magenta",
    "error": "bold red",
    "user": "bold green",
    "ai": "bold blue",
    "memory": "bold yellow",
})

console = Console(theme=custom_theme)

BANNER = """
[bold cyan]
███╗   ███╗███╗   ██╗███████╗███╗   ███╗ ██████╗ ██████╗  █████╗ 
████╗ ████║████╗  ██║██╔════╝████╗ ████║██╔═══██╗██╔══██╗██╔══██╗
██╔████╔██║██╔██╗ ██║█████╗  ██╔████╔██║██║   ██║██████╔╝███████║
██║╚██╔╝██║██║╚██╗██║██╔══╝  ██║╚██╔╝██║██║   ██║██╔══██╗██╔══██║
██║ ╚═╝ ██║██║ ╚████║███████╗██║ ╚═╝ ██║╚██████╔╝██║  ██║██║  ██║
╚═╝     ╚═╝╚═╝  ╚═══╝╚══════╝╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝
[/bold cyan]
[dim]Advanced AI Memory Agent | Powered by LangGraph + Gemini 1.5[/dim]
"""

async def chat_loop(user_id: str = "rohith") -> None:
    """Run an interactive multi-turn chat loop with Rich UI."""
    console.print(BANNER)
    console.print(Panel(f"Active user: [bold green]{user_id}[/bold green]\nCommands: [bold]/memories[/bold], [bold]/clear[/bold], [bold]/user <id>[/bold], [bold]/quit[/bold]", title="Session Started", border_style="cyan"))

    state = State(messages=[])
    context = Context(user_id=user_id)
    turn = 0

    while True:
        try:
            user_input = console.input("[user]You > [/user]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[warning]Goodbye! Your memories have been saved.[/warning]")
            break

        if not user_input:
            continue

        if user_input.lower() == "/quit":
            console.print("\n[warning]Goodbye! Your memories have been saved.[/warning]")
            break

        if user_input.lower() == "/memories":
            await _show_memories(context)
            continue

        if user_input.lower() == "/clear":
            state = State(messages=[])
            turn = 0
            console.print("\n[info][OK] Conversation cleared. Starting fresh![/info]\n")
            continue

        if user_input.lower().startswith("/user "):
            new_id = user_input[6:].strip()
            if new_id:
                user_id = new_id
                context = Context(user_id=user_id)
                state = State(messages=[])
                turn = 0
                console.print(f"\n[info][OK] Switched to user: {user_id}[/info]\n")
            continue

        state.messages.append(HumanMessage(content=user_input))

        with Live(Spinner("dots", text="Mnemora thinking..."), console=console, refresh_per_second=10) as live:
            try:
                result = await graph.ainvoke(state, context=context)
                live.update(Text("")) # Clear spinner
            except Exception as exc:
                live.stop()
                console.print(f"\n[error][ERROR] {exc}[/error]")
                continue

        state = State(
            messages=result.get("messages", state.messages),
            conversation_summary=result.get("conversation_summary", state.conversation_summary),
            turn_count=result.get("turn_count", state.turn_count),
            memory_count=result.get("memory_count", state.memory_count),
        )

        # Extract last AI message
        last_ai = None
        for msg in reversed(state.messages):
            if getattr(msg, "type", None) == "ai" and not getattr(msg, "tool_calls", None):
                last_ai = msg
                break

        if last_ai:
            content = getattr(last_ai, "content", "")
            if isinstance(content, list):
                text = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
            else:
                text = str(content)
            
            console.print(Panel(Markdown(text), title="[ai]Mnemora[/ai]", border_style="blue", expand=False))
        else:
            console.print("[dim](no reply)[/dim]")

        turn += 1
        if turn % 1 == 0:  # Show every turn for now to verify
            console.print(f"\n[info][Stats] Mood: [bold magenta]{state.mood}[/bold magenta] | Memories: {state.memory_count} | Turn: {turn}[/info]\n")
        else:
            print()

async def _show_memories(context: Context) -> None:
    """Print all stored memories for the current user using a Rich Table."""
    from memory_agent.graph import store as agent_store

    results = await agent_store.asearch(("memories", context.user_id), query="", limit=50)

    if not results:
        console.print("\n[info][INFO] No memories stored yet.[/info]\n")
        return

    table = Table(title=f"Memories for '{context.user_id}'", border_style="yellow", show_header=True, header_style="bold yellow")
    table.add_column("Category", style="cyan")
    table.add_column("Importance", justify="center")
    table.add_column("Content")
    table.add_column("Emotion", style="magenta")

    sorted_mems = sorted(results, key=lambda m: m.value.get("importance", 0), reverse=True)

    for mem in sorted_mems:
        v = mem.value
        table.add_row(
            v.get('category', 'other'),
            f"{v.get('importance', '?')}/10",
            v.get('content', ''),
            v.get('emotion', 'neutral')
        )

    console.print(table)
    console.print()

if __name__ == "__main__":
    uid = sys.argv[1] if len(sys.argv) > 1 else "rohith"
    asyncio.run(chat_loop(user_id=uid))