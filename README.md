# Agentic-RAG-with-LangGraph
This perfectly captures the shift from standard "passive" RAG to Active/Agentic RAG. By using the Discovery-to-Action (DTA) strategy with LangGraph, you are teaching the model to act as a triage officer—conserving tokens and compute on trivial requests while executing precision deep-dives when required
# Agentic Research Assistant: RAG with LangGraph (Discovery-to-Action Strategy)

An intelligent, stateful AI agent designed to perform contextual knowledge retrieval on complex compliance documentation using Google Gemini, LangGraph, and a local persistent ChromaDB instance. 

This project demonstrates the **Discovery-to-Action (DTA) Framework**, constructing prompt-driven decision boundaries that optimize token usage and avoid unnecessary database queries by dynamically evaluating whether an incoming request requires vector-store grounding.

---

## Architecture Overview

Standard RAG architectures execute a linear pipeline: every input string hits the vector database regardless of context or necessity. This system implements an orchestrator loop using **LangGraph**, converting your LLM into a routing triage engine.
+------------------+
           |    User Input    |
           +--------+---------+
                    |
                    v
           +------------------+
           |  State: messages |
           +--------+---------+
                    |
                    v
          /-------------------\
         /     Agent Node      \ <=================+
         \  (Gemini Decision)  /                   |
          \-------------------/                    |
                    |                              |
        /// Conditional Router \\\                 |
       ///    (tools_condition)  \\\               |
         /          |          \                   |
        /           |           \                  |
(No Tool)           |       (Call Tool)            |
      /             |             \                |
     v              v              v               |
+--------------+             +---------------+       |
| End Workflow |             |   Tool Node   |       |
|  (Response)  |             | (Chroma Search|       |
+--------------+             +-------+-------+       |
|               |
+---------------+


### The Three Operational Phases

1. **Discovery Phase (Memory & Ingestion):** Unstructured reference documents are tokenized, processed via `RecursiveCharacterTextSplitter` into target lengths (~500 characters), and vectorized utilizing `gemini-embedding-001`. They are indexed within an on-disk instance of ChromaDB.
2. **Technical Phase (Workflow State Machine):** A cyclic computation graph tracks running conversation states using LangGraph. The LLM acts as an autonomous node that evaluates if external reference facts are required, routing dynamically to an execution `ToolNode`.
3. **Action Phase (Deterministic Validation):** The system validates routing logic through deterministic tests—allowing trivial and mathematical questions to exit early while forcing strict data-grounding policies on complex parameters.

---

## Core Features & Design Parameters

* **State Management via Graph Loops:** Utilizes LangGraph's state-tracking dictionary to natively stream token chunks and track tool execution layers cleanly without relying on artificial prompt histories.
* **Strict Fact-Grounding System Prompt:** Engineered with defensive prompt instructions forcing the agent to answer with an absolute phrase (`"I don't know based on the provided context."`) whenever tool-retrieved vector data lacks a precise context match.
* **Token-Conservative Routing:** Prevents unnecessary overhead by ensuring tasks like basic math calculation or standard conversational greetings completely bypass the vector store layer.

---

## Implementation Quickstart

### Prerequisites
Ensure your local Python environment satisfies all dependency boundaries:
```bash
pip install langchain langchain-core langchain-google-genai langgraph chromadb py
