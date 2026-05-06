"""Top-level entry point — delegates to memory_agent.run."""

import asyncio
import sys
from dotenv import load_dotenv

load_dotenv()

from memory_agent.run import chat_loop  # noqa: E402

if __name__ == "__main__":
    uid = sys.argv[1] if len(sys.argv) > 1 else "rohith"
    asyncio.run(chat_loop(user_id=uid))
