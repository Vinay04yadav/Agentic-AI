import asyncio
import os

from agents import Agent, Runner, function_tool, set_tracing_disabled
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env or the environment")

set_tracing_disabled(True)


@function_tool(strict_mode=False)
def history_fun_fact() -> str:
    """Return a short history fact."""
    return "Sharks are older than trees."


groq_client = AsyncOpenAI(
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1",
)
groq_model = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=groq_client,
)

agent = Agent(
    name="History Teacher",
    instructions="Answer history questions briefly. Use the history fact tool when useful.",
    tools=[history_fun_fact],
    model=groq_model,
)


async def main() -> None:
    result = await Runner.run(agent, "Tell me a history fun fact.")
    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
