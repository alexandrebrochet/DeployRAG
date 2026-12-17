
"""
RagLLM - Chaine RAG du chatbot Puls-Events.

Orchestration de la recherche documentaire FAISS
et de la generation de reponses avec Mistral AI.
"""

import os

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
    RunnableParallel
)
from langchain_mistralai import ChatMistralAI

from src.prompts import RAG_PROMPT
from src.retriever import create_retriever


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "MISTRAL_MODEL",
    "mistral-small-latest"
)

TEMPERATURE = float(
    os.getenv("MISTRAL_TEMPERATURE", "0.0")
)
PARIS_TZ = ZoneInfo("Europe/Paris")

def format_local_datetime(value: str) -> str:
    """
    Convertit une date ISO en heure locale francaise.
    """

    if not value:
        return ""

    try:
        dt = datetime.fromisoformat(value)

        if dt.tzinfo is None:
            return value

        local_dt = dt.astimezone(PARIS_TZ)

        return local_dt.strftime(
            "%d/%m/%Y à %H:%M"
        )

    except (ValueError, TypeError):
        return value


def format_documents(
    documents: list[Document]
) -> str:
    """
    Prepare le contexte transmis au LLM.
    """

    if not documents:
        return "Aucun evenement pertinent disponible."

    formatted_documents = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        metadata = document.metadata

        # Suppression des dates UTC presentes
        # dans le texte original du chunk.

        content = "\n".join(
            line
            for line in document.page_content.splitlines()
            if not line.startswith((
                "Date de debut :",
                "Date de fin :"
            ))
        )

        fields = {
            "Titre": metadata.get("title"),
            "Description": metadata.get("description"),
            "Ville": metadata.get("city"),
            "Departement": metadata.get("department"),
            "Region": metadata.get("region"),
            "Lieu": metadata.get("location_name"),
            "Adresse": metadata.get("address"),

            "Date de debut (heure francaise)":
                format_local_datetime(
                    metadata.get("start_date", "")
                ),

            "Date de fin (heure francaise)":
                format_local_datetime(
                    metadata.get("end_date", "")
                ),

            "Conditions": metadata.get("conditions"),
            "Statut": metadata.get("status"),
            "Source": metadata.get("url"),
            "Informations complementaires": content
        }

        lines = [f"EVENEMENT {index}"]

        for label, value in fields.items():

            if value:
                lines.append(f"{label} : {value}")

        formatted_documents.append(
            "\n".join(lines)
        )

    return "\n\n---\n\n".join(formatted_documents)


def create_llm():
    """
    Initialise le modele generatif Mistral.
    """

    if not os.getenv("MISTRAL_API_KEY"):

        raise ValueError(
            "La variable MISTRAL_API_KEY est absente."
        )

    return ChatMistralAI(
        model=MODEL_NAME,
        temperature=TEMPERATURE
    )


def create_rag_chain(retriever=None, llm=None):
    """
    Construit la chaine RAG avec LangChain LCEL.
    """

    if retriever is None:
        retriever = create_retriever()

    if llm is None:
        llm = create_llm()

    retrieval_chain = RunnableParallel(
        question=RunnablePassthrough(),
        documents=retriever,
        current_date=RunnableLambda(
            lambda _: datetime.now(PARIS_TZ).date().isoformat()
        )
    )

    generation_chain = (
        RunnableLambda(
            lambda data: {
                "question": data["question"],
                "context": format_documents(
                    data["documents"]
                ),
                "current_date": data["current_date"]
            }
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    rag_chain = (
        retrieval_chain
        | RunnablePassthrough.assign(
            answer=generation_chain
        )
    )

    return rag_chain
