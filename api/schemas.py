from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Question transmise au système RAG."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question à poser au système RAG.",
        examples=[
            "Quels concerts sont prévus prochainement à Nancy ?"
        ]
    )


class EventSource(BaseModel):
    """Source documentaire récupérée par le retriever."""

    event_id: str
    title: str
    city: str = ""
    url: str = ""


class AskResponse(BaseModel):
    """Réponse générée par le système RAG."""

    question: str
    answer: str

    sources: list[EventSource] = Field(
        default_factory=list,
        description="Événements récupérés par le retriever."
    )

    response_time: float = Field(
        ...,
        ge=0,
        description="Temps de traitement en secondes."
    )


class HealthResponse(BaseModel):
    """Etat de disponibilite de l'API."""

    status: str
    rag_ready: bool
    rebuilding: bool = False
    rebuild_status: str = "idle"
    rebuild_duration: float | None = None

class RebuildResponse(BaseModel):
    """Reponse a une demande de reconstruction."""

    status: str
    message: str