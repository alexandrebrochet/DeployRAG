# Puls-Events — Assistant événementiel RAG

**Version 0.5.0 — Projet OpenClassrooms**  
Auteur : Alexandre Brochet

## 1. Objectif

Ce POC propose un assistant conversationnel permettant de rechercher des événements dans le Grand Est à partir des données publiques Open Agenda. Le RAG (Retrieval-Augmented Generation) associe une recherche documentaire locale à la génération de réponses contextualisées par Mistral AI.

Le périmètre comprend les événements terminés depuis moins d'un an et les événements en cours ou à venir. Le système ne vise pas à garantir l'exhaustivité de l'offre événementielle.

## 2. Architecture

```mermaid
flowchart TD
    A[Open Agenda] --> B[Collecte et prétraitement]
    B --> C[Chunking]
    C --> D[Embeddings E5 sur CPU]
    D --> E[Index FAISS et métadonnées]
    U[Utilisateur] --> F[FastAPI ou chatbot CLI]
    F --> G[Retriever LangChain]
    E --> G
    G --> H[Filtres et classement hybride]
    H --> I[Construction du contexte et prompt]
    I --> J[API Mistral]
    J --> F
    F --> U
    F -->|POST /rebuild| B
```

| Composant | Technologie |
|---|---|
| Langage | Python 3.12.10 |
| Collecte | API Open Agenda via Opendatasoft |
| Prétraitement | Pandas, BeautifulSoup |
| Orchestration | LangChain |
| Embeddings | intfloat/multilingual-e5-base, Hugging Face |
| Base vectorielle | FAISS IndexFlatIP |
| Génération | mistral-small-latest, température 0 |
| API REST | FastAPI, Uvicorn |
| Tests et évaluation | Pytest, HTTPX, Ragas |

## 3. Installation — étape 1

Environnement de référence : Windows, PowerShell, Python 3.12.10 et PyTorch CPU.

```powershell
git clone https://github.com/alexandrebrochet/DeployRAG.git
cd DeployRAG
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
Copy-Item .env.example .env
```

Renseigner `MISTRAL_API_KEY` dans `.env`. Ne jamais publier ce fichier. Le modèle d'embeddings est téléchargé au premier chargement si absent du cache local. Une connexion Internet est nécessaire pour les appels Mistral et la collecte.

`requirements.txt` décrit les dépendances principales ; `requirements.lock.txt` conserve les versions installées. Le verrouillage correspond à Windows ; sa compatibilité Linux sera vérifiée à l'étape Docker.

```powershell
python -X utf8 scripts/check_environment.py
python -X utf8 scripts/test_mistral.py
python -X utf8 scripts/test_embeddings.py
```

Le test Mistral effectue un appel payant à l'API.

### Configuration

| Variable | Valeur de référence |
|---|---|
| MISTRAL_API_KEY | À renseigner localement |
| MISTRAL_MODEL | mistral-small-latest |
| MISTRAL_TEMPERATURE | 0.0 |
| OPENAGENDA_BASE_URL | https://public.opendatasoft.com/api/explore/v2.1 |
| OPENAGENDA_DATASET | evenements-publics-openagenda |
| OPENAGENDA_REGION | Grand Est |
| OPENAGENDA_MAX_EVENTS | 0 (sans limite explicite) |
| EMBEDDING_MODEL | intfloat/multilingual-e5-base |
| EMBEDDING_DEVICE | cpu |
| EMBEDDING_BATCH_SIZE | 32 |
| RAG_DATA_PATH | data |
| FAISS_INDEX_PATH | vectorstore/faiss |
| RETRIEVAL_TOP_K | 5 |
| API_HOST | 127.0.0.1 |
| API_PORT | 8000 |

Les commandes Uvicorn ci-dessous précisent explicitement l'hôte et le port.

## 4. Collecte et préparation — étape 2

Source : [Open Agenda — événements publics](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/).

La collecte filtre la région Grand Est et les événements dont la date de fin est postérieure ou égale à la date de collecte moins un an. Le prétraitement nettoie le HTML, normalise les champs textuels, les dates et les départements, élimine les doublons et les enregistrements inutilisables, et construit un texte documentaire par événement. Des dates atypiques ont été écartées ou signalées pour vérification.

```powershell
python -X utf8 scripts/collect_events.py
python -X utf8 scripts/analyze_events.py
python -X utf8 scripts/preprocess_events.py
```

Corpus initial : 19 857 événements collectés, 19 741 conservés après nettoyage (99,42 %). Les données intermédiaires sont enregistrées dans `data/raw/` et `data/processed/`.

## 5. Vectorisation et indexation — étape 3

Le modèle multilingue E5 produit des vecteurs de 768 dimensions. Les textes sont découpés avec LangChain selon une taille cible de 400 tokens et un chevauchement de 50 tokens. Un rappel du titre et de la ville est ajouté aux chunks des documents longs, dans la limite prévue par le script. La longueur maximale d'entrée du modèle est de 512 tokens.

Les passages sont préfixés par `passage: ` et les questions par `query: `. Les embeddings float32 sont normalisés ; le produit scalaire utilisé par FAISS correspond alors à la similarité cosinus.

```powershell
python -X utf8 scripts/chunk_events.py
python -X utf8 scripts/vectorize_chunks.py
python -X utf8 scripts/build_faiss_index.py
```

L'index et ses métadonnées sont enregistrés dans `vectorstore/faiss/index.faiss` et `vectorstore/faiss/metadata.json`. Les scripts vérifient notamment les dimensions, l'ordre des identifiants, la couverture des événements et la cohérence entre vecteurs et métadonnées.

Corpus de référence : 21 953 chunks pour 19 741 événements, dont 1 206 événements découpés. Longueur maximale observée : 453 tokens, préfixe et tokens spéciaux compris.

## 6. Intégration du RAG — étape 4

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

## 7. API REST — étape 5

### Démarrage

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

L'index et le modèle d'embeddings sont chargés au démarrage, puis réutilisés pour les requêtes. L'API est destinée à un usage local, avec un seul worker.

Documentation interactive : http://127.0.0.1:8000/docs

| Méthode | Route | Fonction |
|---|---|---|
| GET | /health | État du RAG et de la reconstruction |
| POST | /ask | Question et réponse contextualisée |
| POST | /rebuild | Déclenchement de la reconstruction |
| GET | /docs | Swagger UI |
| GET | /openapi.json | Description OpenAPI |

### Poser une question

```powershell
$body = @{question = "Quels concerts sont prévus prochainement à Nancy ?"} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
```

La réponse JSON contient `question`, `answer`, `sources` (identifiant, titre, ville et URL des événements récupérés) et `response_time` en secondes. Les sources sont les candidats récupérés, pas nécessairement les événements effectivement cités dans la réponse.

Les questions vides, trop longues (plus de 2 000 caractères) ou les corps invalides sont rejetés (HTTP 422). Un RAG indisponible renvoie HTTP 503 ; une erreur de traitement renvoie HTTP 500 sans exposer les détails internes.

### Reconstruire l'index

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/rebuild -Method Post
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

La reconstruction est lancée en arrière-plan (HTTP 202). Une seconde demande simultanée est rejetée (HTTP 409). Les cinq scripts de collecte, prétraitement, chunking, vectorisation et indexation sont exécutés dans un espace temporaire. L'ancien RAG reste disponible pendant la reconstruction. Le nouvel index est validé avant activation ; un mécanisme de sauvegarde et de restauration protège l'index précédent en cas d'échec de son remplacement.

Les fichiers intermédiaires temporaires ne remplacent pas `data/processed/`. Le verrou de reconstruction est local au processus : ne pas lancer plusieurs workers. Le mécanisme de remplacement n'est pas une transaction distribuée.

### Tests fonctionnels

Avec l'API démarrée dans un autre terminal :

```powershell
python -X utf8 scripts/api_test.py
python -X utf8 -u scripts/api_test.py --rebuild
```

La seconde commande déclenche une collecte réelle et une vectorisation complète. Elle vérifie les réponses avant, pendant et après reconstruction, ainsi que le rejet d'une reconstruction concurrente. Durée observée de reconstruction : 4 515,48 secondes (environ 1 h 15 min). Le test complet a réussi.

### Corpus de référence et corpus actif

| Indicateur | Référence évaluée | Index reconstruit |
|---|---:|---:|
| Événements | 19 741 | 24 090 |
| Chunks / vecteurs | 21 953 | 27 822 |
| Dimensions | 768 | 768 |
| Évaluation sur 30 questions | Oui | Non |

La reconstruction a ajouté 4 631 identifiants d'événements et en a retiré 282. Cette évolution du corpus ne démontre pas une amélioration de la pertinence des réponses.

## 8. Tests automatisés

| Composant | Tests réussis |
|---|---:|
| Prétraitement | 27 |
| Chunking | 12 |
| Embeddings | 9 |
| Index FAISS | 15 |
| Retriever | 15 |
| Filtres | 52 |
| Recherche lexicale | 41 |
| Chaîne RAG | 19 |
| API | 22 |
| Reconstruction | 14 |
| **Total** | **226** |

Résultat final : **226 tests réussis en 5,25 s**, après installation de Ragas. Les tests de la chaîne RAG et de l'API utilisent des composants simulés pour éviter les appels payants systématiques.

### Reproduire les tests

Les tests d'intégration nécessitent des fichiers intermédiaires et un index issus de la même collecte. Après une reconstruction par l'API, utiliser l'index sauvegardé correspondant aux données intermédiaires initiales :

```powershell
$env:FAISS_INDEX_PATH = "backups/reference_v0.4.0/faiss"
try {
    python -X utf8 -m pytest -q
} finally {
    Remove-Item Env:FAISS_INDEX_PATH
}
```

Les quatre fichiers intermédiaires locaux ont été comparés par SHA-256 à la sauvegarde : ils sont identiques. La sauvegarde est locale et exclue de Git. Sur une installation neuve, il faut d'abord générer un corpus et un index cohérents pour exécuter les tests d'intégration ; la collecte actuelle ne reproduit pas nécessairement le corpus historique.

## 9. Évaluation du RAG

Un échantillon de 150 événements représentant les dix départements du Grand Est a servi à préparer 30 questions-réponses de référence. L'évaluation interroge l'intégralité de l'index de référence.

| Catégorie | Questions |
|---|---:|
| Thématique | 8 |
| Géographique | 5 |
| Temporelle | 5 |
| Informations pratiques | 4 |
| Multicritère | 4 |
| Négative et hors périmètre | 4 |

### Résultats du 17 décembre 2026

| Métrique | Résultat |
|---|---:|
| Hit Rate@5 | 92,31 % (24/26) |
| MRR@5 | 0,9231 |
| Similarité cosinus moyenne des réponses | 0,8668 |
| Temps moyen de réponse | 1,52 s |
| Temps médian | 1,43 s |
| Réponses correctes | 27/30 (90 %) |
| Réponses partiellement correctes | 1/30 (3,33 %) |
| Réponses incorrectes | 2/30 (6,67 %) |

Hit Rate@5 mesure la présence d'un événement attendu parmi les cinq premiers résultats ; MRR mesure l'inverse du rang du premier événement attendu. Ces métriques portent sur les 26 questions ayant un identifiant attendu. La similarité sémantique n'est pas un taux de bonnes réponses.

Les annotations qualitatives proposées avec assistance IA ont été validées par Alexandre Brochet. Cette validation porte sur la conformité aux réponses principales attendues, sans audit exhaustif de chaque détail complémentaire.

### Évaluation Ragas

Ragas 0.4.4 évalue les réponses sauvegardées et leurs contextes reconstruits depuis l'index de référence. Les 120 contextes récupérés ont été retrouvés dans la sauvegarde. Le juge utilise Mistral via un client AsyncOpenAI configuré sur l'API Mistral ; les embeddings restent locaux.

| Métrique | Score moyen | Scores valides |
|---|---:|---:|
| Faithfulness — fidélité au contexte | 0,9311 | 29 |
| Answer Relevancy — pertinence de la réponse | 0,8548 | 30 |
| Context Precision — précision du contexte | 0,8757 | 29 |
| Context Recall — couverture des informations attendues | 0,8966 | 29 |

Sur 120 mesures possibles, 117 sont valides et 3 non calculées faute de contexte pour Q013. Deux erreurs initiales de Faithfulness ont été corrigées par des évaluations ciblées ; les résultats originaux restent conservés. Une erreur était liée à la limite de tokens du juge, augmentée à 8 192. La cause de l'autre erreur n'a pas été reproduite. Les moyennes excluent les mesures non calculées et ne doivent pas être interprétées comme des taux de réponses correctes.

### Scripts d'évaluation

```powershell
python -X utf8 -m scripts.evaluate_rag
python -X utf8 -m scripts.prepare_ragas_dataset
python -X utf8 -m scripts.evaluate_ragas
```

Pour reproduire l'évaluation historique, utiliser la sauvegarde `backups/reference_v0.4.0/` et les questions de référence correspondantes. Les dates relatives et les réponses Mistral peuvent évoluer. Les scripts d'évaluation effectuent des appels payants ; conserver les résultats historiques avant toute nouvelle exécution.

Principaux fichiers de résultats :

- `results/rag_evaluation.json` : résultats bruts.
- `results/rag_evaluation_annotated.json` : annotations qualitatives.
- `results/ragas_dataset.json` : jeu d'évaluation Ragas.
- `results/ragas_evaluation.json` : mesures initiales.
- `results/ragas_evaluation_final.json` : mesures consolidées.
- `results/final_tests_v0.5.0.txt` : tests automatisés.
- `results/api_rebuild_tests.txt` : test réel de reconstruction.

## 10. Limites et perspectives

- Q009 : randonnée attendue à Tournavaux non retrouvée ; le filtre strict sur Sedan est une cause probable.
- Q013 : conférence attendue à Bar-le-Duc non retrouvée ; cause exacte non déterminée.
- Q029 : réponse incomplète sur un événement passé et annulé ; l'exclusion des événements annulés peut expliquer cette limite.
- Les dates récurrentes et certaines expressions temporelles restent difficiles à traiter.
- Le prompt réduit le risque d'hallucination sans le supprimer.
- Le jeu de 30 questions est limité ; les métriques Ragas dépendent également du modèle juge.
- La reconstruction complète est coûteuse en temps CPU ; une indexation incrémentale serait une amélioration possible.
- L'API nécessite Internet pour Mistral et n'intègre pas encore d'authentification. Ne pas l'exposer publiquement en l'état.
- Pas d'historique conversationnel ni d'interface graphique dans le périmètre actuel.

## 11. Organisation du dépôt

```text
DeployRAG/
├── api/                 # FastAPI, schémas, reconstruction
├── src/                 # Retriever, filtres, recherche lexicale, prompt, RAG
├── scripts/             # Collecte, indexation, chatbot et évaluations
├── tests/               # Tests unitaires et d'intégration
├── data/
│   ├── raw/             # Données brutes générées
│   ├── processed/       # Données intermédiaires générées
│   └── evaluation/      # Échantillon et questions de référence
├── vectorstore/faiss/   # Index et métadonnées générés
├── results/             # Résultats des tests et évaluations
├── backups/             # Sauvegardes locales hors Git
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── requirements.lock.txt
└── README.md
```

Les secrets, environnements virtuels, modèles locaux, données brutes et intermédiaires, index et sauvegardes ne sont pas versionnés. Les scripts permettent de reconstruire les données nécessaires.

## 12. Versions et suite du projet

| Version | Étape |
|---|---|
| v0.1.0 | Environnement et validation technique |
| v0.2.0 | Collecte et prétraitement |
| v0.3.0 | Chunking, vectorisation et FAISS |
| v0.4.0 | Intégration du RAG et première évaluation |
| v0.5.0 | API REST, reconstruction et évaluation Ragas |

Prochaine étape : conteneurisation Docker, validation locale, démonstration et présentation de soutenance. Le déploiement sur VPS constitue un complément au POC.
