from dotenv import load_dotenv
from agents import Agent, Runner
from agents.decorators import tool

load_dotenv()

@tool
def history_fun_fact() -> str:
    """Return short history fact"""
    return "Sharks are older than trees"

agent = Agent(
    name="History Teacher",
    instructions="Answer history questions in short. Use history_fun_fact when required",
    tools=[history_fun_fact]
)

def main():
    result = Runner.run(
        agent,
        "Tell me some history fun fact"
    )
    print(result.final_output)

main()