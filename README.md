## Étape 4 — Intégration du RAG et évaluation

### Objectif

Mettre en place un assistant conversationnel capable de recommander des événements dans la région Grand Est à partir des données Open Agenda indexées dans FAISS.

Le système associe une recherche documentaire à un modèle de langage afin de générer des réponses contextualisées, pertinentes et fondées sur les événements disponibles.

### Architecture de la chaîne RAG

La chaîne RAG repose sur les composants suivants :

- LangChain pour l'orchestration de la recherche et de la génération.
- FAISS pour la recherche vectorielle.
- `intfloat/multilingual-e5-base` pour la génération locale des embeddings.
- `mistral-small-latest` pour la génération des réponses.
- Un retriever personnalisé intégrant des filtres et une recherche hybride.
- Un prompt système définissant les règles de génération.

Le modèle Mistral est utilisé avec une température de 0 afin de favoriser la stabilité des réponses.

### Fonctionnement du système

1. Réception de la question de l'utilisateur.
2. Extraction des contraintes géographiques et temporelles.
3. Extraction des mots-clés significatifs.
4. Vectorisation de la question.
5. Recherche sémantique dans l'index FAISS.
6. Application des filtres et exclusion des événements annulés.
7. Calcul du score hybride.
8. Sélection des cinq événements les plus pertinents.
9. Construction du contexte documentaire.
10. Génération de la réponse par Mistral.

### Filtrage géographique et temporel

Le système identifie les villes et départements mentionnés dans la question ainsi que les principales expressions temporelles.

Les filtres permettent notamment de distinguer :

- Les événements à venir ou en cours.
- Les événements passés.
- Les événements correspondant à une date précise.
- Les événements correspondant à une période.
- Les événements situés dans une ville ou un département donné.

Les dates transmises au modèle de langage sont converties dans le fuseau horaire Europe/Paris.

### Recherche hybride

Les premiers essais de recherche sémantique ont montré que certains événements pertinents pouvaient être mal classés, malgré leur présence dans la base vectorielle.

Une composante lexicale a donc été ajoutée au score sémantique :

```text
score_hybride = score_semantique + 0.10 × score_lexical
```

Le coefficient de pondération de 0,10 a été retenu à la suite de plusieurs expérimentations.

Par exemple, pour une recherche de concerts à venir à Nancy, le concert du groupe Sniper est passé de la 28e position à la première position après l'introduction de la recherche hybride.

Cette amélioration a été observée sur un nombre limité de scénarios et ne garantit pas une amélioration systématique pour toutes les questions.

### Prompt et contrôle des réponses

Le prompt système impose notamment au modèle de :

- Utiliser uniquement les informations du contexte documentaire.
- Ne pas inventer d'événements, de dates, de tarifs ou de liens.
- Respecter les critères exprimés par l'utilisateur.
- Ne pas recommander d'événements annulés.
- Signaler les informations manquantes.
- Refuser les demandes hors du périmètre du projet.
- Ne pas présenter les résultats comme exhaustifs.
- Reproduire fidèlement les liens des sources.

Ces instructions réduisent le risque d'hallucination sans garantir leur suppression complète.

### Utilisation du chatbot

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
python -X utf8 -m scripts.chatbot
```

Le chatbot permet de poser plusieurs questions successives sans recharger le modèle d'embeddings et l'index FAISS à chaque interaction.

La gestion d'un historique conversationnel n'a pas été intégrée, conformément au périmètre retenu pour le POC.

### Tests automatisés

Les tests couvrent le prétraitement, le découpage des documents, les embeddings, l'index FAISS, le retriever, les filtres, la recherche lexicale et la chaîne RAG.

| Composant | Nombre de tests |
|---|---:|
| Prétraitement | 27 |
| Chunking | 12 |
| Embeddings | 9 |
| Index FAISS | 15 |
| Retriever | 15 |
| Filtres | 52 |
| Recherche lexicale | 41 |
| Chaîne RAG | 19 |
| **Total** | **190** |

Exécution :

```powershell
python -m pytest -v --tb=short
```

Résultat obtenu : 190 tests réussis.

Les tests unitaires de la chaîne RAG utilisent des composants simulés afin de ne pas dépendre systématiquement de l'API Mistral.

### Jeu d'évaluation

Un échantillon de 150 événements a été constitué à partir des données prétraitées, avec une représentation des dix départements du Grand Est.

Cet échantillon a servi à préparer un jeu de 30 questions-réponses de référence.

| Catégorie | Nombre de questions |
|---|---:|
| Thématique | 8 |
| Géographique | 5 |
| Temporelle | 5 |
| Informations pratiques | 4 |
| Multicritère | 4 |
| Négative et hors périmètre | 4 |
| **Total** | **30** |

L'évaluation utilise l'intégralité de la base vectorielle et non uniquement les événements de l'échantillon.

### Métriques d'évaluation

Les métriques retenues sont :

- Hit Rate@5 : proportion des recherches pour lesquelles un événement attendu apparaît parmi les cinq premiers résultats.
- MRR@5 : moyenne de l'inverse du rang du premier événement attendu.
- Similarité cosinus entre la réponse générée et la réponse de référence.
- Temps de réponse moyen et médian.
- Évaluation