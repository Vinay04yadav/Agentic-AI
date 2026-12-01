import os

from dotenv import load_dotenv
from groq import Groq
from mem0 import Memory
import json

# Load GROQ_API_KEY from .env or the current environment.
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env or the environment")

neo_uri = os.getenv("NEO_CONNECTION_URI")
neo_username = os.getenv("NEO_USERNAME")
neo_password = os.getenv("NEO_PASSWORD")

# Configure Mem0 to use Groq for chat and a local Hugging Face model for embeddings.
config = {
    "version": "v1.1",
    "embedder": {
        "provider": "huggingface",
        "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
    },
    "llm": {
        "provider": "groq",
        "config": {"api_key": groq_api_key, "model": "openai/gpt-oss-20b"},
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": neo_uri,
            "username": neo_username,
            "password": neo_password
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            # Use a new collection because all-MiniLM-L6-v2 produces 384-d vectors.
            # The existing default "mem0" collection expects 1536-d vectors.
            "collection_name": "mem0_all_minilm_l6_v2",
            "embedding_model_dims": 384,
            "host": "localhost",
            "port": 6333,
        },
    }
}

# Create a client for adding, searching, and managing memories.
mem_client = Memory.from_config(config)
groq_client = Groq(api_key=groq_api_key)

user_id = "vinay"

while True:
    user_query = input(">>> ")
    # if not user_query:
    #     raise ValueError("Please enter a message before asking the assistant.")

    search_memory = mem_client.search(query=user_query, filters={'user_id': "vinay"}) # without this we are just storing the memory in qdrant but not retrieving it anywhere (no use) -> we will get a dictionary here in search_memory

    # search() returns a dictionary; iterate its "results" list
    search_results = search_memory["results"]
    memories = [
        f"ID: {memory['id']}\nMemory: {memory['memory']}"
        for memory in search_results
    ]

    system_prompt = f"Here is the context about the user: {json.dumps(memories)}"

    # Groq's chat-completions response exposes generated text at
    # response.choices[0].message.content.
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ],
    )

    ai_response = response.choices[0].message.content
    if ai_response is None:
        raise RuntimeError("Groq returned no text content.")

    print(f"AI res: {ai_response}")
    # Let Mem0 extract facts from the user's message. This requires an LLM call
    # and may hit Groq's rate limit.
    mem_client.add(
        messages=[{"role": "user", "content": user_query}],
        user_id=user_id,
        infer=True,
    )
    print("User message saved as a memory.")

# Graph storage note:
# This project pins mem0ai==2.2.1. The Mem0 OSS SDK removed its external graph
# store integration in version 2.0.0, so this version does not write graph data
# to Neo4j Aura. The graph_store block above is not enough to enable that
# integration. infer=True still extracts facts, but this script stores those
# facts in Qdrant.
#
# Option 1: Use the legacy Mem0 graph integration. Pin mem0ai to a version
# earlier than 2.0.0 (update requirements.txt and reinstall in a compatible
# environment), and add "enable_graph": True to config above. Keep infer=True.
# Re-add or reprocess memories after switching; existing Qdrant memories are
# not automatically copied into Neo4j.
#
# Option 2: Keep the current Mem0 version and write structured facts to Neo4j
# yourself. Convert extracted information into entities and relations first;
# for example, map "User's name is Vinay" to a User node property and
# "User likes tea" to a LIKES relationship. Use parameters and MERGE so
# repeating the write does not create duplicate nodes or relationships:
#
# from neo4j import GraphDatabase
# driver = GraphDatabase.driver(neo_uri, auth=(neo_username, neo_password))
# with driver.session() as session:
#     session.run(
#         """
#         MERGE (u:User {id: $user_id})
#         SET u.name = $name
#         MERGE (t:Thing {name: $thing})
#         MERGE (u)-[:LIKES]->(t)
#         """,
#         user_id=user_id,
#         name="Vinay",
#         thing="tea",
#     )
# driver.close()
#
# In this second option, the application must perform the extraction and the
# Neo4j write explicitly; Mem0 will not turn its Qdrant results into Aura
# relationships automatically.