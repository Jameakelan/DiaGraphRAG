from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_retriever.strategies import Eager
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_graph_retriever import GraphRetriever
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.data import GRAPH_DOCUMENTS_PATH, load_graph_documents


SELECTED_GRAPH_TYPES = {"text_unit", "community_report"}
GRAPH_EDGES = [
    ("entities", "entities"),
    ("communities", "communities"),
    ("section", "section"),
    ("document_id", "document_id"),
]


@dataclass
class DiaRAGResponse:
    answer: str
    sources: list[dict[str, Any]]


class DiaRAG:
    def __init__(
        self,
        data_path: Path = GRAPH_DOCUMENTS_PATH,
        embedding_model: str = "all-minilm",
        llm_model: str = "llama3.2:1b",
        selected_graph_types: set[str] | None = None,
    ) -> None:
        self.data_path = data_path
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.selected_graph_types = selected_graph_types or SELECTED_GRAPH_TYPES

        self.docs: list[Document] = []
        self.selected_docs: list[Document] = []
        self.vector_store: InMemoryVectorStore | None = None
        self.retriever: GraphRetriever | None = None
        self.llm: ChatOllama | None = None
        self.eager = Eager(k=8, start_k=2, max_depth=2)

    def start(self) -> DiaRAG:
        self.docs = self.load_graph_rag_docs()
        self.selected_docs = self.filter_selected_docs(self.docs)
        self.vector_store = self.create_vector_store(self.selected_docs)
        self.retriever = self.create_retriever(self.vector_store)
        self.llm = ChatOllama(model=self.llm_model, temperature=0)
        return self

    def stop(self) -> DiaRAG:
        self.docs = []
        self.selected_docs = []
        self.vector_store = None
        self.retriever = None
        self.llm = None
        return self

    def activate(self) -> DiaRAG:
        if self.retriever is None or self.llm is None:
            self.start()
        return self

    def load_graph_rag_docs(self) -> list[Document]:
        docs: list[Document] = []
        for item in load_graph_documents():
            metadata = item.get("metadata") or {}
            docs.append(
                Document(
                    id=item.get("id") or metadata.get("id"),
                    page_content=item.get("page_content") or item.get("text") or "",
                    metadata=metadata,
                )
            )
        return docs

    def filter_selected_docs(self, docs: list[Document]) -> list[Document]:
        return [
            doc
            for doc in docs
            if doc.metadata.get("graph_doc_type") in self.selected_graph_types
        ]

    def create_vector_store(self, documents: list[Document]) -> InMemoryVectorStore:
        return InMemoryVectorStore.from_documents(
            documents=documents,
            embedding=OllamaEmbeddings(model=self.embedding_model),
        )

    def create_retriever(self, vector_store: InMemoryVectorStore) -> GraphRetriever:
        return GraphRetriever(
            store=vector_store,
            edges=GRAPH_EDGES,
            strategy=self.eager,
        )

    def retrieve(self, query: str, limit: int = 8) -> list[Document]:
        self.activate()
        if self.retriever is None:
            raise RuntimeError("DiaRAG retriever is not initialized")
        return list(self.retriever.invoke(query))[:limit]

    def answer(self, question: str, limit: int = 8) -> DiaRAGResponse:
        docs = self.retrieve(question, limit=limit)
        if self.llm is None:
            raise RuntimeError("DiaRAG LLM is not initialized")

        messages = self.get_prompt_template().invoke(
            {
                "context": self.format_docs(docs),
                "question": question,
            }
        )
        response = self.llm.invoke(messages)
        return DiaRAGResponse(
            answer=str(response.content),
            sources=self.serialize_docs(docs),
        )

    def stream_answer(self, question: str, limit: int = 8) -> Iterator[dict[str, Any]]:
        docs = self.retrieve(question, limit=limit)
        yield {"type": "sources", "sources": self.serialize_docs(docs)}

        if self.llm is None:
            raise RuntimeError("DiaRAG LLM is not initialized")

        messages = self.get_prompt_template().invoke(
            {
                "context": self.format_docs(docs),
                "question": question,
            }
        )

        for chunk in self.llm.stream(messages):
            content = getattr(chunk, "content", "")
            if content:
                yield {"type": "token", "content": content}

    def get_prompt_template(self) -> ChatPromptTemplate:
        template = """
คุณคือผู้ช่วยตอบคำถามจากเอกสาร

ให้ใช้เฉพาะ Context ด้านล่างเท่านั้น
ถ้า Context มีข้อมูลที่เกี่ยวข้อง ให้ตอบจากข้อมูลนั้น
ถ้า Context ไม่มีข้อมูลที่เกี่ยวข้องจริง ๆ ค่อยตอบว่า "ข้อมูลที่ดึงมายังไม่เพียงพอ"

คำตอบต้อง:
- ตอบเป็นภาษาไทย
- อธิบายสั้น กระชับ
- ห้ามใช้ความรู้ภายนอก
- ไม่ต้องใส่อ้างอิง

Context:
{context}

Question:
{question}

Answer:
"""
        return ChatPromptTemplate.from_template(template)

    @staticmethod
    def format_docs(docs: list[Document]) -> str:
        blocks = []
        for doc in docs:
            metadata = doc.metadata
            blocks.append(
                f"[id={metadata.get('id') or doc.id}; type={metadata.get('graph_doc_type')}]\n"
                f"{doc.page_content}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def serialize_docs(docs: list[Document]) -> list[dict[str, Any]]:
        return [
            {
                "id": doc.metadata.get("id") or doc.id,
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in docs
        ]


dia_rag = DiaRAG()
