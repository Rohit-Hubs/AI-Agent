from langgraph.store.memory import InMemoryStore
import asyncio

async def test():
    store = InMemoryStore()
    await store.aput(("test",), "key", {"val": 1})
    print(f"Dir: {dir(store)}")
    # Look for storage-like attributes
    for attr in dir(store):
        if "storage" in attr.lower() or "data" in attr.lower():
            print(f"Found attribute: {attr}")

if __name__ == "__main__":
    asyncio.run(test())
