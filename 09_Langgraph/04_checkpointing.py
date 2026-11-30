# Checkpointing saves a graph's state so it can be resumed later. This example
# stores a Groq chat's message history in MongoDB: turns with "thread-1" share
# history, while "thread-2" starts with a separate conversation.

import os
from typing import Annotated

# Load MONGODB_URI from the environment or a local .env file.
from dotenv import load_dotenv

# LangChain message classes represent system instructions and chat turns.
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

# MongoDBSaver is LangGraph's MongoDB-backed checkpoint storage implementation.
from langgraph.checkpoint.mongodb import MongoDBSaver

# StateGraph builds the graph; START and END mark its entry and exit.
from langgraph.graph import END, START, StateGraph

# add_messages tells LangGraph to append message updates to the existing history.
from langgraph.graph.message import add_messages

# ChatGroq connects LangChain's message interface to a Groq-hosted model.
from langchain_groq import ChatGroq

# TypedDict describes the keys and value types in the graph's state dictionary.
from typing_extensions import TypedDict

# Read MONGODB_URI from .env when provided; otherwise use local MongoDB.
load_dotenv()
mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env or the environment")

# The model generates each reply using the conversation passed to it.
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0,
)


class ChatState(TypedDict):
    # Annotated attaches add_messages as the reducer: new messages are appended
    # to the existing conversation instead of replacing its message list.
    messages: Annotated[list[AnyMessage], add_messages]


def call_llm(state: ChatState) -> dict:
    """Send the saved conversation to Groq and return its reply."""
    # Add instructions for the model, then provide all messages restored for this
    # thread by the MongoDB checkpointer.
    response = llm.invoke(
        [
            SystemMessage(content="You are a helpful assistant. Use chat history when relevant."),
            *state["messages"],
        ]
    )
    # Returning a message update lets add_messages append Groq's reply to the state.
    return {"messages": [response]}


# StateGraph builds a graph whose nodes read and update ChatState.
graph_builder = StateGraph(ChatState)
# add_node registers a Python function under a name used by the graph.
graph_builder.add_node("call_llm", call_llm)
# add_edge sets the order: start, run the node, then finish.
graph_builder.add_edge(START, "call_llm")
graph_builder.add_edge("call_llm", END)


def invoke_with_thread(graph, thread_id: str, user_text: str) -> str:
    """Run one turn using the checkpoint history identified by thread_id."""
    # LangGraph uses this ID to load and save this conversation's checkpoints.
    config = {"configurable": {"thread_id": thread_id}}
    # invoke runs the graph once; the checkpointer restores and saves this thread.
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
    )
    return result["messages"][-1].content


def main() -> None:
    """Build the checkpointed graph and demonstrate two independent threads."""
    # MongoDBSaver stores graph checkpoints in MongoDB. MongoDB must be running
    # at MONGODB_URI; the saver is closed automatically when this block ends.
    # from_conn_string opens a saver using the MongoDB connection URI.
    with MongoDBSaver.from_conn_string(mongodb_uri) as checkpointer:
        # compile(checkpointer=...) enables state persistence for graph runs.
        graph = graph_builder.compile(checkpointer=checkpointer)

        # The second turn in thread-1 can see the first turn's saved state.
        print(
            "thread-1, turn 1:",
            invoke_with_thread(graph, "thread-1", "My favorite color is green."),
        )
        print(
            "thread-1, turn 2:",
            invoke_with_thread(graph, "thread-1", "What is my favorite color?"),
        )

        # thread-2 has a different ID, so it has no history from thread-1.
        print(
            "thread-2, turn 1:",
            invoke_with_thread(graph, "thread-2", "What is my favorite color?"),
        )


if __name__ == "__main__":
    main()