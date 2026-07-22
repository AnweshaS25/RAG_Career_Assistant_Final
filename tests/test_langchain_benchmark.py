import time
import tempfile

from src.loader import load_pdfs
from src.splitter import split_documents
from src.vector_store import build_vector_store
from src.retriever import get_retriever
from src.llm import get_llm
from src.prompts import RAG_PROMPT

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

from statistics import mean, stdev


class MetricsCollector:
    def __init__(self):
        self.records = []

    def add_record(self, timings):
        self.records.append(timings)

    def summary(self):
        if not self.records:
            return {}

        stages = {}

        for record in self.records:
            for stage, value in record.items():
                stages.setdefault(stage, []).append(value)

        summary = {}

        for stage, values in stages.items():
            summary[stage] = {
                "average": mean(values),
                "minimum": min(values),
                "maximum": max(values),
                "standard_deviation": stdev(values) if len(values) > 1 else 0.0,
                "runs": len(values),
            }

        return summary


queries = [
    "What is this project about?",
    "What are the functional dependencies?",
    "Is there data flow diagrams present here?",
]

pdf_paths = [
    "data/BTechProject1_Final.pdf"
]

collector = MetricsCollector()

t0 = time.perf_counter()
documents = load_pdfs(pdf_paths)
loader_time = time.perf_counter() - t0

t0 = time.perf_counter()
chunks = split_documents(documents)
splitter_time = time.perf_counter() - t0

t0 = time.perf_counter()
vector_store = build_vector_store(chunks)
index_time = time.perf_counter() - t0

retriever = get_retriever(vector_store)

llm = get_llm()

document_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=RAG_PROMPT,
)

rag_chain = create_retrieval_chain(
    retriever=retriever,
    combine_docs_chain=document_chain,
)

for query in queries:

    timings = {}

    t0 = time.perf_counter()

    response = rag_chain.invoke(
        {
            "input": query,
        }
    )

    timings["total"] = time.perf_counter() - t0

    collector.add_record(timings)

    print(f"Loader time   : {loader_time:.4f}s")
    print(f"Splitter time : {splitter_time:.4f}s")
    print(f"Index time    : {index_time:.4f}s")

    print(f"\nQuestion: {query}")
    print(response["answer"])

print("\n========== LANGCHAIN BENCHMARK ==========\n")
print(collector.summary())