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
    # Store the user's message directly. infer=False skips Mem0's large LLM
    # extraction prompt, which can exceed Groq's current TPM limit.
    mem_client.add(
        messages=[{"role": "user", "content": user_query}],
        user_id=user_id,
        infer=False, # it is done intentionally, infer True let's the mem0 model extract information but in free tier I was hitting limit. keeping it False will simply store the exact message from user as memory
    )
    print("User message saved as a memory.")