"""
policy_search.py
================
The RAG agent's retriever: a small policy knowledge base, the in-memory vector
store built from it, and the search_policies tool that queries it.

  - Knowledge base: every policy in agents/data/policies.json, one chunk each
  - Embeddings: Voyage AI (voyage-4-lite)
  - Vector store: langchain_core InMemoryVectorStore (no external DB needed)
  - Tool: search_policies(query), semantic search returning the top-3 chunks

The tool returns the chunks as a ToolMessage artifact as well as text.
retrieved_chunks() collects them from a run so the agent can put them on the
DeepEval trace as retrieval_context.
"""

from functools import cache

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_voyageai import VoyageAIEmbeddings

from agents.data import POLICIES


# ---------------------------------------------------------------------------
# Knowledge base — every policy text in agents/data/policies.json, one chunk each.
# ---------------------------------------------------------------------------
POLICY_DOCS = [text for topic in POLICIES.values() for text in topic.values()]


# ---------------------------------------------------------------------------
# Build the vector store once, on the first search, so importing this module
# makes no embedding call (the Voyage free tier allows 3 requests/minute).
# ---------------------------------------------------------------------------
@cache
def get_vector_store() -> InMemoryVectorStore:
    """Embed POLICY_DOCS into an in-memory vector store and return it."""
    store = InMemoryVectorStore(embedding=VoyageAIEmbeddings(model="voyage-4-lite"))
    store.add_texts(POLICY_DOCS)
    return store


# ---------------------------------------------------------------------------
# Retrieval tool — returns top-3 policy chunks for a query.
# The model sees the joined text; the chunk list rides along as the
# ToolMessage artifact so the entry point can put it on the trace.
# ---------------------------------------------------------------------------
@tool(response_format="content_and_artifact")
def search_policies(query: str) -> tuple[str, list[str]]:
    """Search the customer-support knowledge base for policy information."""
    docs = get_vector_store().similarity_search(query, k=3)
    chunks = [doc.page_content for doc in docs]
    return "\n\n".join(chunks), chunks


def retrieved_chunks(messages: list) -> list[str]:
    """Return the chunks every search_policies call in a run retrieved, in order, deduplicated."""
    chunks = [
        chunk
        for msg in messages
        if isinstance(msg, ToolMessage) and msg.name == search_policies.name
        for chunk in msg.artifact or []
    ]
    return list(dict.fromkeys(chunks))
