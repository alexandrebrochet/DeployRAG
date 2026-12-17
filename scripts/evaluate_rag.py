"""Evaluation du RAG sur les questions annotees, sans nouveau modele."""
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

from src.retriever import create_retriever
from src.rag_chain import create_rag_chain

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/evaluation/questions.json'
OUTPUT = ROOT / 'results'
REFERENCE_DATE = '2026-12-17'


def retrieval_metrics(expected, retrieved):
    if not expected:
        return None, None
    expected = set(map(str, expected))
    rank = next((i for i, event_id in enumerate(retrieved[:5], 1)
                 if str(event_id) in expected), None)
    return int(rank is not None), 1 / rank if rank else 0.0


def semantic_similarity(embeddings, reference, answer):
    # E5: meme prefixe pour une comparaison symetrique.
    a, b = np.asarray(embeddings.embed_documents([
        'query: ' + reference, 'query: ' + answer
    ]), dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not denominator:
        raise ValueError('Vecteur nul')
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))


def save_results(rows, summary):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'rag_evaluation.json').write_text(
        json.dumps({'summary': summary, 'results': rows}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    with (OUTPUT / 'rag_evaluation.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def summarize(rows, started_at, loading_seconds):
    successful = [r for r in rows if not r['error']]
    def avg(key):
        values = [r[key] for r in successful if r[key] is not None]
        return mean(values) if values else None
    times = [r['response_seconds'] for r in successful]
    return {'started_at': started_at, 'reference_date': REFERENCE_DATE,
            'questions': len(rows), 'successful': len(successful),
            'errors': len(rows) - len(successful),
            'retrieval_questions': sum(r['hit_at_5'] is not None for r in successful),
            'hit_rate_at_5': avg('hit_at_5'), 'mrr_at_5': avg('reciprocal_rank_at_5'),
            'mean_similarity': avg('semantic_similarity'),
            'mean_response_seconds': avg('response_seconds'),
            'median_response_seconds': median(times) if times else None,
            'loading_seconds': loading_seconds}


def main():
    questions = json.loads(INPUT.read_text(encoding='utf-8'))
    required = {'id', 'category', 'question', 'reference_answer', 'expected_event_ids', 'expected_facts', 'source_urls'}
    if not questions or any(not required <= q.keys() for q in questions):
        raise ValueError('Jeu de questions invalide')
    if len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Identifiants de questions dupliques')
    started_at = datetime.now(ZoneInfo('Europe/Paris')).isoformat()
    if started_at[:10] != REFERENCE_DATE:
        print('ATTENTION : date differente de la reference ; les filtres utilisent la date reelle.')
    if any((OUTPUT / name).exists() for name in ('rag_evaluation.json', 'rag_evaluation.csv')):
        raise FileExistsError('Archivez les anciens resultats avant une nouvelle evaluation.')
    start = perf_counter()
    retriever = create_retriever(k=5)
    chain = create_rag_chain(retriever=retriever)
    loading = perf_counter() - start
    rows = []
    for i, q in enumerate(questions, 1):
        row = {**q, 'answer': '', 'retrieved_event_ids': [], 'retrieved_sources': [],
               'hit_at_5': None, 'reciprocal_rank_at_5': None,
               'semantic_similarity': None, 'response_seconds': None,
               'human_rating': '', 'human_comment': '', 'error': ''}
        try:
            start = perf_counter()
            result = chain.invoke(q['question'])
            row['response_seconds'] = perf_counter() - start
            row['answer'] = result['answer']
            row['retrieved_event_ids'] = [str(d.metadata['event_id']) for d in result['documents']]
            row['retrieved_sources'] = [d.metadata for d in result['documents']]
            row['hit_at_5'], row['reciprocal_rank_at_5'] = retrieval_metrics(
                q['expected_event_ids'], row['retrieved_event_ids'])
            row['semantic_similarity'] = semantic_similarity(
                retriever.embeddings, q['reference_answer'], row['answer'])
            print(f"[{i}/{len(questions)}] {q['id']} : similarite={row['semantic_similarity']:.4f}, temps={row['response_seconds']:.2f}s")
        except Exception as exc:
            # Ne pas enregistrer de message HTTP susceptible de contenir des secrets.
            row['error'] = type(exc).__name__
            print(f"[{i}/{len(questions)}] {q['id']} : ERREUR {row['error']}")
        rows.append(row)
        summary = summarize(rows, started_at, loading)
        save_results(rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
