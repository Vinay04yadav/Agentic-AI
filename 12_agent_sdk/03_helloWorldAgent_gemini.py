import asyncio
import os

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is missing from .env or the environment")


def history_fun_fact() -> str:
    """Return a short history fact."""
    return "Sharks are older than trees."


agent = Agent(
    name="history_teacher",
    model="gemini-3.8-flash",
    instruction="Answer history questions briefly. Use the history fact tool when useful.",
    tools=[history_fun_fact],
)


async def main() -> None:
    runner = InMemoryRunner(agent=agent)
    events = await runner.run_debug("Tell me a history fun fact.", quiet=True)
    for event in events:
        if event.is_final_response() and event.content:
            print(event.content.parts[0].text)


if __name__ == "__main__":
    asyncio.run(main())
