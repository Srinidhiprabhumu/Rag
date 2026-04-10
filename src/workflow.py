"""RAG with LangGraph."""

from typing import TypedDict
from langgraph.graph import StateGraph, END
from src.grok_llm import GrokLLM
from src.loaders import load_document
from src.chunking import chunk_documents
from src.vector_store import VectorStore

# Lazy load embeddings to avoid slow startup
_emb = None
_llm = None
_vs = None

def get_emb():
    global _emb
    if _emb is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _emb

def get_llm():
    global _llm
    if _llm is None:
        _llm = GrokLLM()
    return _llm

def get_vs():
    global _vs
    if _vs is None:
        _vs = VectorStore()
    return _vs

class State(TypedDict):
    file_path: str
    query: str
    docs: list
    chunks: list
    context: list
    response: str
    top_k: int

def load_n(state: State) -> State:
    state["docs"] = load_document(state["file_path"])
    return state

def chunk_n(state: State) -> State:
    state["chunks"] = chunk_documents(state["docs"], 1000, 200)
    return state

def embed_n(state: State) -> State:
    texts = [d.page_content for d in state["chunks"]]
    embs = get_emb().embed_documents(texts)
    get_vs().add(state["chunks"], embs)
    return state

def retrieve_n(state: State) -> State:
    state["context"] = get_vs().query(get_emb().embed_query(state["query"]), state.get("top_k", 5))
    return state

def gen_n(state: State) -> State:
    state["response"] = get_llm().generate(state["query"], state["context"])
    return state

def build():
    workflow = StateGraph(State)
    workflow.add_node("load", load_n)
    workflow.add_node("chunk", chunk_n)
    workflow.add_node("embed", embed_n)
    workflow.add_node("retrieve", retrieve_n)
    workflow.add_node("generate", gen_n)
    
    workflow.add_edge("load", "chunk")
    workflow.add_edge("chunk", "embed")
    workflow.add_edge("embed", END)
    workflow.set_entry_point("load")
    
    return workflow.compile()

class RAG:
    def __init__(self):
        self.graph = build()
    
    def ingest(self, f):
        state = {"file_path": f, "query": "", "docs": [], "chunks": [], "context": [], "response": "", "top_k": 5}
        result = self.graph.invoke(state)
        return {"status": "ok", "chunks": len(result["chunks"])}
    
    def query(self, q, k=5):
        state = {"file_path": "", "query": q, "docs": [], "chunks": [], "context": [], "response": "", "top_k": k}
        state = retrieve_n(state)
        state = gen_n(state)
        return {"status": "ok", "response": state["response"], "docs": len(state["context"])}



