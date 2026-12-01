# Agentic AI Learning Notes

This repository contains code-based notes and small examples collected while
learning about agentic AI, including tokenization, vector embeddings, and API
usage, tool calling, and retrieval-augmented generation (RAG).

## Contents

| File or folder | Summary |
| --- | --- |
| [`.gitignore`](.gitignore) | Excludes local virtual environments, Python cache files, environment files, and generated embedding outputs from Git. |
| [`01_tokenization/`](01_tokenization/) | Examples and notes about tokenization. |
| [`01_tokenization/main.py`](01_tokenization/main.py) | Uses `tiktoken` with the GPT-4o encoding to encode a text string into tokens and decode a token list back into text. |
| [`02_Embeddings/`](02_Embeddings/) | Examples and notes about vector embeddings. |
| [`02_Embeddings/vector_embedding_demo.py`](02_Embeddings/vector_embedding_demo.py) | Creates word embeddings with Sentence Transformers; demonstrates cosine similarity, PCA visualizations, NumPy and SQLite storage, FAISS indexing, and vector compression. |
| [`03_OpenAI_API/`](03_OpenAI_API/) | Examples calling OpenAI and Gemini models through Python SDKs. |
| [`03_OpenAI_API/main.py`](03_OpenAI_API/main.py) | Sends a chat-completion request to OpenAI using the OpenAI Python SDK. |
| [`03_OpenAI_API/gemini_openai.py`](03_OpenAI_API/gemini_openai.py) | Calls Gemini through the OpenAI-compatible API endpoint and prints the generated text. |
| [`03_OpenAI_API/gemini.py`](03_OpenAI_API/gemini.py) | Calls Gemini directly through Google's Gen AI Python SDK and prints the generated text. |
| [`04_prompts/`](04_prompts/) | Examples of prompt-engineering techniques using Gemini and Groq. |
| [`04_prompts/01_zeroShot.py`](04_prompts/01_zeroShot.py) | Demonstrates zero-shot prompting by giving the model instructions without examples. |
| [`04_prompts/02_fewShot.py`](04_prompts/02_fewShot.py) | Demonstrates few-shot prompting by including example question-and-answer pairs to guide the model's responses. |
| [`04_prompts/03_chainOfThought.py`](04_prompts/03_chainOfThought.py) | Demonstrates a staged prompt with JSON-formatted START, PLAN, and OUTPUT messages, including a manually supplied assistant message. |
| [`04_prompts/04_automatedCOT.py`](04_prompts/04_automatedCOT.py) | Demonstrates a bounded multi-turn Gemini conversation using JSON steps. |
| [`04_prompts/05_personaBased.py`](04_prompts/05_personaBased.py) | Demonstrates persona-based prompting through Groq's OpenAI-compatible API. |
| [`04_prompts/prompt_styles.md`](04_prompts/prompt_styles.md) | Notes and examples comparing Alpaca instruction prompts, OpenAI-compatible chat messages, and Llama `[INST]` prompts. |
| [`05_weatherAgent/`](05_weatherAgent/) | Weather-agent examples using Groq and wttr.in. |
| [`05_weatherAgent/main.py`](05_weatherAgent/main.py) | Introduces Groq chat completions and fetches weather directly from wttr.in. |
| [`05_weatherAgent/agent.py`](05_weatherAgent/agent.py) | Uses Groq's native function-calling flow to look up weather and return the result to the model. |
| [`05_weatherAgent/agent_json_steps.py`](05_weatherAgent/agent_json_steps.py) | Demonstrates a separate JSON-step approach for requesting and handling a weather lookup. |
| [`06_RAG/`](06_RAG/) | A basic PDF indexing example using local embeddings and Qdrant. |
| [`06_RAG/index.py`](06_RAG/index.py) | Loads `NodeJSNotes.pdf`, splits its pages into overlapping chunks, embeds them with `all-MiniLM-L6-v2`, and indexes them in Qdrant. |
| [`06_RAG/chat.py`](06_RAG/chat.py) | Embeds a user question with the same local model, retrieves similar PDF chunks from Qdrant, and asks Groq to answer using that context. |
| [`06_RAG/NodeJSNotes.pdf`](06_RAG/NodeJSNotes.pdf) | PDF document used as input for the RAG indexing example. |
| [`06_RAG/docker-compose.yml`](06_RAG/docker-compose.yml) | Docker Compose configuration for running a local Qdrant vector database. |
| [`07_RAG_Queue/`](07_RAG_Queue/) | FastAPI and RQ example that processes RAG questions as background jobs using Redis-compatible Valkey. |
| [`07_RAG_Queue/client/rq_client.py`](07_RAG_Queue/client/rq_client.py) | Creates an RQ queue connection to the local Valkey service. |
| [`07_RAG_Queue/client/__init__.py`](07_RAG_Queue/client/__init__.py) | Marks the client directory as a Python package. |
| [`07_RAG_Queue/docker-compose.yml`](07_RAG_Queue/docker-compose.yml) | Starts Valkey, the Redis-compatible store used by RQ. |
| [`07_RAG_Queue/queues/server.py`](07_RAG_Queue/queues/server.py) | Provides FastAPI endpoints to enqueue a chat query and retrieve its job result. |
| [`07_RAG_Queue/queues/worker.py`](07_RAG_Queue/queues/worker.py) | Retrieves relevant PDF chunks, asks Groq to answer, and returns the answer as the queued job result. |
| [`07_RAG_Queue/queues/main.py`](07_RAG_Queue/queues/main.py) | Starts the FastAPI application with Uvicorn. |
| [`08_Image/`](08_Image/) | Example of sending an image and a text prompt to a vision-capable Groq model. |
| [`08_Image/main.py`](08_Image/main.py) | Sends an image URL with a captioning prompt to Groq and prints the model's response. |
| [`09_Langgraph/`](09_Langgraph/) | Introductory LangGraph examples for graph state and LLM-backed nodes. |
| [`09_Langgraph/01_chat.py`](09_Langgraph/01_chat.py) | Builds a simple graph with a shared message state, two nodes, and start/end edges. |
| [`09_Langgraph/02_llm_chatbot.py`](09_Langgraph/02_llm_chatbot.py) | Builds a one-node LangGraph chatbot that sends system and user messages to a Groq-hosted LLM. |
| [`09_Langgraph/03_conditionalNode.py`](09_Langgraph/03_conditionalNode.py) | Uses Groq to draft and evaluate an answer, then conditionally returns it or asks Gemini for a replacement. |
| [`10_memory_agent/`](10_memory_agent/) | Mem0 memory-agent example using Groq, local Hugging Face embeddings, and Qdrant. |
| [`10_memory_agent/01_memory.py`](10_memory_agent/01_memory.py) | Runs an interactive Groq chat, retrieves user-scoped memories from Mem0, and stores each user message directly in Qdrant. |
| [`10_memory_agent/02_graph_memory.py`](10_memory_agent/02_graph_memory.py) | Extracts facts with Mem0 and stores them in Qdrant; documents the Neo4j Aura integration limitation and options for graph writes. |
| [`10_memory_agent/docker-compose.yml`](10_memory_agent/docker-compose.yml) | Starts the local Qdrant vector database used by the Mem0 example. |
| [`11_VoiceAgent/`](11_VoiceAgent/) | A basic voice-agent example with speech recognition, Groq responses, and local text-to-speech. |
| [`11_VoiceAgent/main.py`](11_VoiceAgent/main.py) | Records a microphone query, transcribes it, asks Groq for a response, and reads the response aloud with `pyttsx3`. |
| [`12_agent_sdk/`](12_agent_sdk/) | Minimal agent examples using the OpenAI Agents SDK with OpenAI or Groq, and Google ADK with Gemini. |
| [`12_agent_sdk/01_helloWorldAgent.py`](12_agent_sdk/01_helloWorldAgent.py) | Creates a small OpenAI Agents SDK agent with a history-fact tool. |
| [`12_agent_sdk/02_helloWorldAgent_groq.py`](12_agent_sdk/02_helloWorldAgent_groq.py) | Uses the OpenAI Agents SDK with Groq's OpenAI-compatible chat-completions API and a history-fact tool. |
| [`12_agent_sdk/03_helloWorldAgent_gemini.py`](12_agent_sdk/03_helloWorldAgent_gemini.py) | Creates the same simple tool-using agent with Google ADK and Gemini. |
| [`12_agent_sdk/requirements_google_adk.txt`](12_agent_sdk/requirements_google_adk.txt) | Google ADK dependencies for a separate virtual environment, avoiding its `google-genai` version conflict with the root LangChain dependencies. |
| [`requirements.txt`](requirements.txt) | Pinned dependencies for the tokenization, embeddings, API, voice, agent SDK, RAG, queue, LangGraph, and Mem0 examples. |

The embedding demo generates `embeddings.npy`, `embeddings_demo.db`, and (when
FAISS is installed) `embeddings.faiss` in the current directory. These generated
files and local Python virtual environments are excluded from Git.

## API examples

The API examples make live requests and require API keys. Create a `.env` file
in the repository root with the key or keys needed for the scripts:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GOOGLE_API_KEY=your_google_ai_api_key
GROQ_API_KEY=your_groq_api_key
OPENAI_API_KEY=your_openai_api_key
NEO_CONNECTION_URI=your_neo4j_connection_uri
NEO_USERNAME=your_neo4j_username
NEO_PASSWORD=your_neo4j_password
```

The Gemini scripts use `GEMINI_API_KEY`; the voice agent, `05_personaBased.py`,
the `05_weatherAgent` scripts, LangGraph examples, `10_memory_agent`, and
`12_agent_sdk/02_helloWorldAgent_groq.py` use `GROQ_API_KEY`.
`03_OpenAI_API/main.py` and `12_agent_sdk/01_helloWorldAgent.py` use
`OPENAI_API_KEY`. The conditional LangGraph example and
`12_agent_sdk/03_helloWorldAgent_gemini.py` use `GOOGLE_API_KEY`. The `.env`
file is ignored by Git and should never be committed.

Run an API example from the repository root:

```bash
python 03_OpenAI_API/gemini.py
python 03_OpenAI_API/gemini_openai.py
python 03_OpenAI_API/main.py
python 04_prompts/05_personaBased.py
python 05_weatherAgent/main.py
python 05_weatherAgent/agent.py
python 05_weatherAgent/agent_json_steps.py
python 08_Image/main.py
python 09_Langgraph/02_llm_chatbot.py
python 09_Langgraph/03_conditionalNode.py
python 10_memory_agent/01_memory.py
python 10_memory_agent/02_graph_memory.py
python 11_VoiceAgent/main.py
python 12_agent_sdk/01_helloWorldAgent.py
python 12_agent_sdk/02_helloWorldAgent_groq.py
```

The Google ADK example uses a separate environment because its `google-genai`
dependency conflicts with the version required by the root LangChain Google
integration. From the repository root, create and activate that environment,
install its dependencies, and run the Gemini agent:

```bash
python3 -m venv 12_agent_sdk/insidevenv
source 12_agent_sdk/insidevenv/bin/activate
python -m pip install -r 12_agent_sdk/requirements_google_adk.txt
python 12_agent_sdk/03_helloWorldAgent_gemini.py
```

## Getting started

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Run the tokenization example:

```bash
python 01_tokenization/main.py
```

Run the embedding demo from the repository root:

```bash
python 02_Embeddings/vector_embedding_demo.py
```

Pass a word or phrase to also rank the demo words by similarity to your query:

```bash
python 02_Embeddings/vector_embedding_demo.py ocean
```

The first run downloads the `all-MiniLM-L6-v2` model. FAISS indexing is optional;
install `faiss-cpu` separately to enable it.

## RAG indexing example

The RAG example uses a local Sentence Transformers model for embeddings, so it
does not need an embedding API key. The model is downloaded the first time it is
used. Start Qdrant from the repository root:

```bash
docker compose -f 06_RAG/docker-compose.yml up -d
```

Then index the sample PDF:

```bash
python 06_RAG/index.py
```

The script stores the document chunks in the `learning_rag` Qdrant collection
at `http://localhost:6333`. To ask a question against the indexed PDF, run:

```bash
python 06_RAG/chat.py
```

The chat example uses the local embedding model and requires `GROQ_API_KEY` in
the root `.env` file to generate an answer.

## Background RAG queue

The queue example uses the Qdrant collection created above and the same
`GROQ_API_KEY`. Start Valkey:

```bash
docker compose -f 07_RAG_Queue/docker-compose.yml up -d
```

In one terminal, start an RQ worker from the queue project directory:

```bash
cd 07_RAG_Queue
rq worker default
```

In another terminal, start the FastAPI server from that same directory:

```bash
cd 07_RAG_Queue
python -m queues.main
```

Open `http://127.0.0.1:8000/docs` to submit a query to `POST /chat`. The endpoint
returns a job ID; use `GET /job-status` with that ID to check for the result.

## Mem0 memory agent

The `01_memory.py` example uses Groq for chat, the local
`sentence-transformers/all-MiniLM-L6-v2` model for 384-dimensional embeddings,
and Qdrant to store user messages. It retrieves matching messages for the
current user and includes them as context for Groq. Mem0's LLM-based extraction
is disabled for writes, so the exact user message is stored without a second
Groq extraction request.

The `02_graph_memory.py` example enables Mem0 extraction, so facts from a user
message are stored in Qdrant in extracted form. However, this repository pins
`mem0ai==2.2.1`, and the Mem0 OSS SDK removed its external `graph_store`
integration in version 2.0.0. As a result, the Neo4j Aura settings in this
example do not write those facts to Neo4j; enabling extraction alone does not
create Aura nodes or relationships.

To use Mem0's former Neo4j integration, use a compatible Mem0 OSS release
before 2.0.0 and set `enable_graph=True` in its configuration. Alternatively,
keep the current Mem0 version and explicitly write extracted entities and
relationships to Neo4j with the Neo4j driver. Existing Qdrant facts are not
automatically migrated into Neo4j.

Start Qdrant from the repository root:

```bash
docker compose -f 10_memory_agent/docker-compose.yml up -d
```

Then run the interactive memory agent:

```bash
python 10_memory_agent/01_memory.py
```

The first run downloads the local embedding model. This example uses the
`mem0_all_minilm_l6_v2` Qdrant collection to match its 384-dimensional vectors
and requires `GROQ_API_KEY` in the root `.env` file.
