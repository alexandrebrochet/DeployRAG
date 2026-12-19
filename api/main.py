import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    BackgroundTasks
)

from api.schemas import (
    AskRequest,
    AskResponse,
    EventSource,
    HealthResponse,
    RebuildResponse
)

from src.rag_chain import create_rag_chain
from api.rebuild import (
    recover_index,
    rebuild_vectorstore,
    REBUILD_LOCK
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialisation et arrêt du système RAG."""

    logger.info("Initialisation du système RAG...")

    app.state.rag_chain = None
    app.state.rebuilding = False

    app.state.rebuild_status = "idle"
    app.state.rebuild_duration = None

    start = perf_counter()

    recover_index()

    app.state.rag_chain = create_rag_chain()

    elapsed = perf_counter() - start

    logger.info(
        "Système RAG initialisé en %.2f secondes.",
        elapsed
    )

    try:
        yield
    finally:
        app.state.rag_chain = None
        logger.info("Arrêt du système RAG.")


app = FastAPI(
    title="Puls-Events - API RAG",
    description=(
        "API REST permettant de rechercher des événements "
        "dans la région Grand Est à partir des données "
        "Open Agenda et d'un système RAG."
    ),
    version="0.5.0",
    lifespan=lifespan
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Système"],
    summary="Vérifier la disponibilité de l'API"
)
def health(request: Request):
    """Retourne l'etat de disponibilite du systeme RAG."""

    state = request.app.state

    rag_ready = state.rag_chain is not None

    return HealthResponse(
        status="ok" if rag_ready else "unavailable",
        rag_ready=rag_ready,
        rebuilding=state.rebuilding,
        rebuild_status=state.rebuild_status,
        rebuild_duration=state.rebuild_duration
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Poser une question au système RAG",
    responses={
        422: {"description": "Requête invalide"},
        503: {"description": "Système RAG indisponible"},
        500: {"description": "Erreur interne"}
    }
)
def ask(payload: AskRequest, request: Request):
    """
    Recherche les événements pertinents dans FAISS
    et génère une réponse contextualisée avec Mistral.
    """

    rag_chain = request.app.state.rag_chain

    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="Le système RAG est indisponible."
        )

    start = perf_counter()

    try:
        result = rag_chain.invoke(payload.question)

        sources = []

        for document in result["documents"]:
            metadata = document.metadata

            sources.append(
                EventSource(
                    event_id=str(
                        metadata.get("event_id") or ""
                    ),
                    title=metadata.get("title") or "",
                    city=metadata.get("city") or "",
                    url=metadata.get("url") or ""
                )
            )

        elapsed = perf_counter() - start

        logger.info(
            "Question traitée en %.2f secondes.",
            elapsed
        )

        return AskResponse(
            question=payload.question,
            answer=result["answer"],
            sources=sources,
            response_time=round(elapsed, 3)
        )

    except Exception as exc:
        logger.error(
            "Erreur pendant le traitement RAG : %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Une erreur est survenue pendant le traitement."
        ) from exc


def rebuild_task(app: FastAPI):
    """Execute la reconstruction en arriere-plan."""

    start = perf_counter()

    try:

        logger.info("Reconstruction de la base vectorielle.")

        new_chain = rebuild_vectorstore()

        # Activation de la nouvelle chaine RAG.
        app.state.rag_chain = new_chain

        app.state.rebuild_status = "success"

        logger.info("Nouvelle chaine RAG active.")

    except Exception as exc:

        app.state.rebuild_status = "failed"

        logger.error(
            "Echec de la reconstruction : %s",
            type(exc).__name__
        )

    finally:

        app.state.rebuild_duration = round(
            perf_counter() - start,
            3
        )

        app.state.rebuilding = False

        REBUILD_LOCK.release()

        logger.info(
            "Fin de la reconstruction : %s (%.2f s)",
            app.state.rebuild_status,
            app.state.rebuild_duration
        )

@app.post(
    "/rebuild",
    response_model=RebuildResponse,
    status_code=202,
    tags=["Système"],
    summary="Reconstruire la base vectorielle",
    responses={
        409: {
            "description": "Reconstruction deja en cours"
        }
    }
)
def rebuild(
    request: Request,
    background_tasks: BackgroundTasks
):
    """
    Lance la collecte Open Agenda, le preprocessing,
    le chunking, la vectorisation et la reconstruction
    de l'index FAISS en arriere-plan.
    """

    if not REBUILD_LOCK.acquire(blocking=False):

        raise HTTPException(
            status_code=409,
            detail="Une reconstruction est deja en cours."
        )

    try:

        request.app.state.rebuilding = True
        request.app.state.rebuild_status = "running"
        request.app.state.rebuild_duration = None

        background_tasks.add_task(
            rebuild_task,
            request.app
        )

        return RebuildResponse(
            status="accepted",
            message="Reconstruction lancee en arriere-plan."
        )

    except Exception:

        request.app.state.rebuilding = False
        request.app.state.rebuild_status = "failed"

        REBUILD_LOCK.release()

        raise