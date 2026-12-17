"""RagLLM - Tests de la chaine RAG sans appel externe."""
from datetime import datetime
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src import rag_chain as rag
from src.prompts import RAG_PROMPT


@pytest.mark.parametrize('value,expected', [
    ('2027-01-15T19:30:00+00:00', '15/01/2027 à 20:30'),
    ('2027-07-15T19:30:00+00:00', '15/07/2027 à 21:30'),
    ('2027-07-15T23:30:00+00:00', '16/07/2027 à 01:30'),
    ('2027-01-15T20:30:00+01:00', '15/01/2027 à 20:30'),
    ('2027-01-15T19:30:00', '2027-01-15T19:30:00'),
    ('date invalide', 'date invalide'),
    ('', ''),
    (None, ''),
])
def test_format_local_datetime(value, expected):
    assert rag.format_local_datetime(value) == expected


@pytest.fixture
def document():
    return Document(
        page_content='Concert fictif de jazz\nDate de debut : 2027-01-15T19:30:00+00:00\nDate de fin : 2027-01-15T21:30:00+00:00',
        metadata={
            'event_id': 'test-1', 'title': 'Concert de jazz',
            'description': 'Un concert fictif', 'city': 'Nancy',
            'department': 'Meurthe-et-Moselle', 'region': 'Grand Est',
            'location_name': 'Salle de test', 'address': 'Adresse fictive',
            'start_date': '2027-01-15T19:30:00+00:00',
            'end_date': '2027-01-15T21:30:00+00:00',
            'conditions': '10 euros', 'status': 'Programmé',
            'url': 'https://example.org/events/test-1', 'score': 0.9,
        },
    )


def test_format_documents_empty():
    assert rag.format_documents([]) == 'Aucun evenement pertinent disponible.'


def test_format_documents_metadata(document):
    context = rag.format_documents([document])
    for label, key in [('Titre','title'), ('Description','description'),
                       ('Ville','city'), ('Departement','department'),
                       ('Region','region'), ('Lieu','location_name'),
                       ('Adresse','address'), ('Conditions','conditions'),
                       ('Statut','status'), ('Source','url')]:
        assert f'{label} : {document.metadata[key]}' in context
    assert 'Informations complementaires : Concert fictif de jazz' in context
    assert '0.9' not in context


def test_format_documents_local_dates(document):
    context = rag.format_documents([document])
    assert 'Date de debut (heure francaise) : 15/01/2027 à 20:30' in context
    assert 'Date de fin (heure francaise) : 15/01/2027 à 22:30' in context
    assert '2027-01-15T19:30:00+00:00' not in context
    assert '2027-01-15T21:30:00+00:00' not in context


def test_format_documents_missing_metadata():
    context = rag.format_documents([Document(page_content='Texte seul')])
    assert context == 'EVENEMENT 1\nInformations complementaires : Texte seul'


def test_format_documents_multiple(document):
    second = Document(page_content='Autre evenement', metadata={'title': 'Exposition'})
    context = rag.format_documents([document, second])
    assert context.startswith('EVENEMENT 1\n')
    assert '\n\n---\n\nEVENEMENT 2\nTitre : Exposition' in context


def test_create_llm_missing_key(monkeypatch):
    monkeypatch.delenv('MISTRAL_API_KEY', raising=False)
    with pytest.raises(ValueError, match='MISTRAL_API_KEY'):
        rag.create_llm()


def test_create_llm_configuration(monkeypatch):
    monkeypatch.setenv('MISTRAL_API_KEY', 'fake-test-key')
    constructor = Mock()
    monkeypatch.setattr(rag, 'ChatMistralAI', constructor)
    assert rag.create_llm() is constructor.return_value
    constructor.assert_called_once_with(model=rag.MODEL_NAME, temperature=rag.TEMPERATURE)


def test_prompt_variables():
    assert set(RAG_PROMPT.input_variables) == {'question', 'context', 'current_date'}


@pytest.fixture
def fixed_date(monkeypatch):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 10, 13, 30, tzinfo=rag.PARIS_TZ).astimezone(tz)
    monkeypatch.setattr(rag, 'datetime', FixedDatetime)
    return '2026-12-10'


def test_rag_chain_result(document, fixed_date):
    retrieve = Mock(return_value=[document])
    generate = Mock(return_value=AIMessage(content='Un concert est disponible.'))
    chain = rag.create_rag_chain(RunnableLambda(lambda q: retrieve(q)),
                                 RunnableLambda(lambda p: generate(p)))
    question = 'Quels concerts à Nancy ?'
    result = chain.invoke(question)
    assert result == {'question': question, 'documents': [document],
                      'current_date': fixed_date, 'answer': 'Un concert est disponible.'}
    retrieve.assert_called_once_with(question)
    generate.assert_called_once()
    messages = generate.call_args.args[0].to_messages()
    assert [m.type for m in messages] == ['system', 'human']
    assert f'Date actuelle : {fixed_date}' in messages[0].content
    assert question in messages[1].content
    assert rag.format_documents([document]) in messages[1].content


def test_rag_chain_empty_context(fixed_date):
    generate = Mock(return_value=AIMessage(content='Aucun résultat identifié.'))
    chain = rag.create_rag_chain(RunnableLambda(lambda _: []),
                                 RunnableLambda(lambda p: generate(p)))
    result = chain.invoke('Concert à Nancy')
    assert result['documents'] == []
    assert result['answer'] == 'Aucun résultat identifié.'
    messages = generate.call_args.args[0].to_messages()
    assert 'Aucun evenement pertinent disponible.' in messages[1].content


def test_rag_chain_default_components(monkeypatch, fixed_date):
    retriever_factory = Mock(return_value=RunnableLambda(lambda _: []))
    llm_factory = Mock(return_value=RunnableLambda(lambda _: AIMessage(content='Réponse simulée')))
    monkeypatch.setattr(rag, 'create_retriever', retriever_factory)
    monkeypatch.setattr(rag, 'create_llm', llm_factory)
    chain = rag.create_rag_chain()
    assert chain.invoke('Question de test')['answer'] == 'Réponse simulée'
    retriever_factory.assert_called_once_with()
    llm_factory.assert_called_once_with()
