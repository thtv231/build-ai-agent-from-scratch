"""
Documents tools for searching TechHub product documentation and policies.

These tools provide semantic search over:
- Product documentation (specs, features, setup guides)
- Store policies (returns, warranties, shipping)

The vectorstore is pre-built from markdown documents and uses:
- Configurable embeddings (HuggingFace by default, or OpenAI)
- InMemoryVectorStore for fast retrieval
- VectorStoreRetriever for proper tracing and Runnable interface
- Metadata filtering to separate products from policies

Tools use response_format="content_and_artifact" to return both:
- Formatted content string for the LLM
- Raw Document objects as artifacts for downstream processing and LangSmith tracing
"""

import re  # ADAPTED COPY: was `import pickle` (offline stand-in below)
from pathlib import Path  # ADAPTED COPY: added

from langchain_core.documents import Document
from langchain_core.tools import tool

# ADAPTED COPY: the imports of InMemoryVectorStore and config.DEFAULT_VECTORSTORE_PATH were removed (stand-in below)

# Module-level vectorstore and retrievers (lazy loaded)
_vectorstore = None
_product_retriever = None
_policy_retriever = None


class _KeywordStore:
    """ADDED in the adapted copy: an OFFLINE STAND-IN for the embedding vectorstore.

    The original loads a pickled InMemoryVectorStore with HuggingFace embeddings
    (sentence-transformers/all-mpnet-base-v2, a model download and load). Our copy
    keeps the same documents and metadata, cuts them into chunks of at most about
    1000 characters at blank lines (the original: RecursiveCharacterTextSplitter
    1000 / 200; importing langchain_text_splitters here pulls in torch), and ranks
    chunks by how many query words they contain. Only `as_retriever(...)` and the
    retriever's `invoke` are used.
    """

    def __init__(self, docs):
        self.docs = docs

    def as_retriever(self, search_type="similarity", search_kwargs=None):
        store, kw = self, dict(search_kwargs or {})

        class _Retriever:
            def invoke(self, query):
                words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
                pool = [d for d in store.docs if kw.get("filter", lambda d: True)(d)]
                scored = [(sum(d.page_content.lower().count(w) for w in words), i, d) for i, d in enumerate(pool)]
                scored = [s for s in scored if s[0] > 0]
                scored.sort(key=lambda s: (-s[0], s[1]))
                return [d for _, _, d in scored[: kw.get("k", 4)]]

        return _Retriever()


def get_vectorstore():
    """Lazy load the document store (ADAPTED COPY: offline keyword stand-in, see _KeywordStore)."""
    global _vectorstore
    if _vectorstore is None:
        root = Path(__file__).resolve().parent.parent / "data" / "documents"
        docs = []
        for md_file in sorted((root / "products").glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            meta = {"source": str(md_file.name), "doc_type": "product", "product_id": md_file.stem}
            if text.split("\n")[0].startswith("# "):
                meta["product_name"] = text.split("\n")[0][2:].strip()
            docs.append(Document(page_content=text, metadata=meta))
        for md_file in sorted((root / "policies").glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": str(md_file.name), "doc_type": "policy", "policy_name": md_file.stem}))
        chunks = []
        for doc in docs:
            part = ""
            for para in doc.page_content.split("\n\n"):
                if part and len(part) + len(para) > 1000:
                    chunks.append(Document(page_content=part.strip(), metadata=dict(doc.metadata)))
                    part = ""
                part += para + "\n\n"
            if part.strip():
                chunks.append(Document(page_content=part.strip(), metadata=dict(doc.metadata)))
        _vectorstore = _KeywordStore(chunks)

    return _vectorstore


def get_product_retriever():
    """Lazy load the product documents retriever.

    Creates the retriever on first call, then returns the cached instance
    for all subsequent calls.

    Returns:
        VectorStoreRetriever: Cached retriever for product documents.
    """
    global _product_retriever
    if _product_retriever is None:
        vectorstore = get_vectorstore()
        _product_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 3,
                "filter": lambda doc: doc.metadata.get("doc_type") == "product",
            },
        )
    return _product_retriever


def get_policy_retriever():
    """Lazy load the policy documents retriever.

    Creates the retriever on first call, then returns the cached instance
    for all subsequent calls.

    Returns:
        VectorStoreRetriever: Cached retriever for policy documents.
    """
    global _policy_retriever
    if _policy_retriever is None:
        vectorstore = get_vectorstore()
        _policy_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 2,
                "filter": lambda doc: doc.metadata.get("doc_type") == "policy",
            },
        )
    return _policy_retriever


@tool(response_format="content_and_artifact")
def search_product_docs(query: str) -> tuple[str, list[Document]]:
    """Search product documentation for specifications, features, and details.

    Use this tool when users ask about:
    - Product specifications (CPU, RAM, storage, ports, etc.)
    - Features and capabilities
    - Setup and usage instructions
    - Technical details
    - Product comparisons

    Args:
        query: What to search for (e.g., "USB-C ports on MacBook", "Sony headphone battery life")

    Returns:
        Tuple of (formatted_content, documents) where:
        - formatted_content: Clean string for the LLM with product info
        - documents: List of raw Document objects for downstream use and tracing
    """
    retriever = get_product_retriever()

    # Use retriever to get documents (better tracing in LangSmith)
    results = retriever.invoke(query)

    if not results:
        return "No relevant product documentation found.", []

    # Format results with sources for the LLM
    formatted_results = []
    for doc in results:
        product_name = doc.metadata.get("product_name", "Unknown Product")
        product_id = doc.metadata.get("product_id", "")
        formatted_results.append(f"[{product_name} ({product_id})]\n{doc.page_content}")

    # Return tuple: (content for LLM, raw docs as artifact)
    return "\n\n---\n\n".join(formatted_results), results


@tool(response_format="content_and_artifact")
def search_policy_docs(query: str) -> tuple[str, list[Document]]:
    """Search store policies including returns, warranties, and shipping information.

    Use this tool when users ask about:
    - Return and refund policies
    - Warranty coverage and terms
    - Shipping information and timelines
    - Customer support policies
    - General store policies

    Args:
        query: What policy information to find (e.g., "return policy", "warranty coverage", "shipping times")

    Returns:
        Tuple of (formatted_content, documents) where:
        - formatted_content: Clean string for the LLM with policy info
        - documents: List of raw Document objects for downstream use and tracing
    """
    retriever = get_policy_retriever()

    # Use retriever to get documents (better tracing in LangSmith)
    results = retriever.invoke(query)

    if not results:
        return "No relevant policy information found.", []

    # Format results with sources for the LLM
    formatted_results = []
    for doc in results:
        policy_name = doc.metadata.get("policy_name", "Unknown Policy")
        formatted_results.append(f"[{policy_name}]\n{doc.page_content}")

    # Return tuple: (content for LLM, raw docs as artifact)
    return "\n\n---\n\n".join(formatted_results), results
