import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env or the environment")

gemini_api_key = os.getenv("GOOGLE_API_KEY")
if not gemini_api_key:
    raise RuntimeError("GEMINI_API_KEY is missing from .env or the environment")

# Groq writes the first answer and also checks whether it answers the question.
groq_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0,
)

# Gemini is used only when the evaluator asks for another answer.
gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
    api_key=gemini_api_key,
    temperature=0,
)


class State(TypedDict):
    user_query: str
    groq_output: str | None
    evaluation: str | None
    is_good: bool | None
    final_output: str | None


def chatbot(state: State) -> dict:
    """Generate the first answer with Groq."""
    print("\n[Groq node] Generating an initial answer...")
    response = groq_llm.invoke(state["user_query"])
    return {"groq_output": response.content}


def evaluate_response(state: State) -> dict:
    """Ask Groq to decide whether its first answer is good enough."""
    print("\n[Evaluator node] Checking the Groq answer...")
    evaluation = groq_llm.invoke(
        [
            SystemMessage(
                content=(
                    "Judge whether the draft directly and adequately answers the "
                    "question. Reply with exactly PASS or RETRY."
                )
            ),
            HumanMessage(
                content=(
                    f"Question: {state['user_query']}\n"
                    f"Draft answer: {state['groq_output']}"
                )
            ),
        ]
    )

    verdict = evaluation.content.strip().upper() # Gets the reply’s text, removes whitespace at its beginning and end, and converts it to uppercase. For example, " pass " becomes "PASS"
    print(f"[Evaluator node] Verdict: {verdict}")
    return {
        "evaluation": verdict,
        "is_good": verdict == "PASS",
    }

    # NOTE:
    """
    In LangGraph, a node returns a dictionary whose keys name the state fields it wants to update. Those keys match fields defined in State.
    For example, if the state before this node is:
    {
    "user_query": "What is 2 + 2?",
    "groq_output": "The answer is 4.",
    "evaluation": None,
    "is_good": None,
    "final_output": None,
    }
    and evaluator's reply is PASS, it returns:
    {"evaluation": "PASS", "is_good": True}

    LangGraph merges those updates into the existing state, so the question and draft answer remain available to later nodes. choose_next_node can then read state["is_good"] and choose the next route
    """


def choose_next_node(state: State) -> Literal["use_groq", "use_gemini"]:
    """Return a route label based on the evaluator's result."""
    if state["is_good"]:
        return "use_groq"
    return "use_gemini"


def chatbot_gemini(state: State) -> dict:
    """Generate a replacement answer with Gemini when Groq's answer needs work."""
    print("\n[Gemini node] Groq's answer needs work; asking Gemini...")
    response = gemini_llm.invoke(
        [
            SystemMessage(
                content="Answer the user's question clearly and accurately."
            ),
            HumanMessage(
                content=(
                    f"Question: {state['user_query']}\n"
                    f"Previous answer to improve: {state['groq_output']}"
                )
            ),
        ]
    )
    return {"final_output": response.content}


def endnode(state: State) -> dict:
    """Choose and display the answer from the path that ran."""
    answer = state["groq_output"] if state["is_good"] else state["final_output"]
    print(f"\nFinal answer: {answer}")
    return {"final_output": answer}


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("evaluate_response", evaluate_response)
graph_builder.add_node("chatbot_gemini", chatbot_gemini)
graph_builder.add_node("endnode", endnode)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", "evaluate_response")

# The condition function returns a route label. This mapping connects each label
# to the graph node that should run next.
graph_builder.add_conditional_edges(
    "evaluate_response", # node name: str
    choose_next_node, # this is not a node but a function, that's why not in ""
    {
        "use_groq": "endnode", # if use_groq is returned that go to end node
        "use_gemini": "chatbot_gemini", # if use_gemini is returned go to chatbot_gemini node.
    },
)

graph_builder.add_edge("chatbot_gemini", "endnode")
graph_builder.add_edge("endnode", END)

graph = graph_builder.compile()

user_query = input("> ")
result = graph.invoke(
    {
        "user_query": user_query,
        "groq_output": None,
        "evaluation": None,
        "is_good": None,
        "final_output": None,
    }
)


# one of the issues right now here is that if we run the program once, it stores the state and updates it but if we rerun it, the state is gone, the history is gone. for example if one time I tell it that my name is vinay and I want it to remember it. but the moment I stop the program and re-run it asking "what is my name", the LLM doesn't know because it again starts from the fresh state. To fix this we use checkpointing (using langgraph)

# checkpoints: The state of thread at a particular point in time is called a checkpoint. Checkpoint is a snapshot of graph state saved at each super-step and is represented by StateSnapshot object with the following properties:
# 1. config -> config associated with this checkpoint
# 2. metadata -> Metadata associated with this checkpoint.
# 3. values -> Values of the node names to execute next in the graph.
# 4. tasks -> A tuple of Prege1Task objects that contain information about next tasks to be executed. If the step was previously attempted, it will include error information. If graph was interrupted dynamically from within a node, tasks will contain additional data associated with interrupts.

# NOTE: for checkpointing we use mongoDB.