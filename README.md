# RagLLM — Puls-Events

## 1. Présentation du projet

Ce projet est réalisé dans le cadre d'une formation OpenClassrooms.

Il consiste à développer une preuve de concept (POC) d'un assistant conversationnel intelligent permettant aux utilisateurs de rechercher des événements culturels, sportifs et associatifs à partir de questions formulées en langage naturel.

Le système repose sur une architecture RAG (Retrieval-Augmented Generation), combinant une recherche sémantique dans une base documentaire et un modèle de langage génératif.

## 2. Objectifs

- Collecter des événements depuis Open Agenda.
- Nettoyer et structurer les données collectées.
- Découper les textes en chunks et générer leurs embeddings.
- Indexer les vecteurs dans une base FAISS.
- Rechercher les événements pertinents.
- Générer des réponses contextualisées avec Mistral AI.
- Exposer les fonctionnalités via une API REST.
- Évaluer la pertinence et les performances du système.
- Conteneuriser l'application avec Docker.

## 3. Périmètre géographique et temporel

Le périmètre retenu est la région Grand Est, avec un an d'historique et les événements à venir. Le filtre temporel repose sur la date de fin des événements. Tous les types d'événements sont conservés, sous réserve des règles de nettoyage.

Source : https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/

## 4. Architecture technique

| Composant | Technologie |
|---|---|
| Langage | Python 3.12 |
| Collecte | API Open Agenda via Opendatasoft, Requests |
| Preprocessing | Pandas, BeautifulSoup |
| Découpage | LangChain RecursiveCharacterTextSplitter |
| Orchestration RAG | LangChain |
| Modèle génératif | Mistral AI — mistral-small-latest |
| Embeddings | intfloat/multilingual-e5-base |
| Moteur de calcul | PyTorch CPU |
| Base vectorielle | FAISS — IndexFlatIP |
| Similarité | Cosinus |
| Retriever | LangChain BaseRetriever personnalisé |
| API REST prévue | FastAPI |
| Serveur ASGI prévu | Uvicorn |
| Tests automatisés | Pytest |
| Conteneurisation prévue | Docker |
| Gestion de versions | Git |

## 5. Fonctionnement général

### Indexation (réalisée)

```text
Open Agenda
    ↓
Collecte des événements
    ↓
Nettoyage et structuration
    ↓
Découpage en chunks
    ↓
Embeddings Hugging Face
    ↓
Index FAISS + métadonnées
```

### Recherche et génération

```text
Question utilisateur
    ↓
Vectorisation de la question
    ↓
Recherche FAISS
    ↓
Retriever LangChain : documents et métadonnées
    ↓
Construction du contexte (prévue)
    ↓
Mistral AI (intégration RAG prévue)
    ↓
Réponse contextualisée (prévue)
```

La recherche sémantique est opérationnelle. La chaîne RAG complète et son API restent à développer.

## 6. Organisation du projet

Principaux fichiers et répertoires :

```text
RagLLM/
├── api/
├── src/
│   ├── __init__.py
│   └── retriever.py
├── scripts/
│   ├── check_environment.py
│   ├── test_embeddings.py
│   ├── test_mistral.py
│   ├── collect_events.py
│   ├── analyze_events.py
│   ├── preprocess_events.py
│   ├── analyze_text_lengths.py
│   ├── chunk_events.py
│   ├── vectorize_chunks.py
│   ├── build_faiss_index.py
│   └── test_retriever.py
├── data/
│   ├── raw/
│   │   └── events.json
│   ├── processed/
│   │   ├── events.json
│   │   ├── chunks.json
│   │   ├── chunk_embeddings.npy
│   │   └── chunk_embedding_ids.json
│   └── evaluation/
├── vectorstore/
│   └── faiss/
│       ├── index.faiss
│       └── metadata.json
├── tests/
│   ├── test_preprocessing.py
│   ├── test_chunking.py
│   ├── test_chunk_embeddings.py
│   ├── test_faiss_index.py
│   └── test_retriever.py
├── docs/
├── results/
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements.lock.txt
└── README.md
```

Les données et index sont des fichiers générés, destinés à être reconstruits localement. Cette organisation sera complétée au cours du développement.

## 7. Prérequis

- Python 3.12 et Git.
- Une connexion Internet.
- Une clé API Mistral AI et un budget actif pour les tests de génération.
- Un espace disque suffisant pour les dépendances, les données et le modèle d'embeddings.

Aucun GPU n'est nécessaire pour cette preuve de concept. La collecte, la vectorisation locale et la recherche FAISS ne nécessitent pas d'appel à Mistral.

## 8. Installation sous Windows

Depuis la racine du projet, dans PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

Le fichier `requirements.lock.txt` correspond à l'environnement Windows utilisé pendant le développement. La compatibilité Linux sera validée lors de la conteneurisation.

## 9. Configuration

```powershell
Copy-Item .env.example .env
```

Renseigner la clé API Mistral et vérifier les paramètres du projet :

```dotenv
MISTRAL_API_KEY=votre_cle_api
MISTRAL_MODEL=mistral-small-latest
MISTRAL_TEMPERATURE=0.0
OPENAGENDA_BASE_URL=https://public.opendatasoft.com/api/explore/v2.1
OPENAGENDA_DATASET=evenements-publics-openagenda
OPENAGENDA_REGION="Grand Est"
OPENAGENDA_MAX_EVENTS=0
EMBEDDING_MODEL=intfloat/multilingual-e5-base
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=32
FAISS_INDEX_PATH=vectorstore/faiss
RETRIEVAL_TOP_K=5
API_HOST=0.0.0.0
API_PORT=8000
```

`OPENAGENDA_MAX_EVENTS=0` permet de collecter tous les événements correspondant aux filtres. Le fichier `.env` ne doit jamais être publié dans Git.

## 10. Validation de l'environnement

```powershell
python scripts/check_environment.py
```

Ce script vérifie Python, les dépendances, PyTorch, FAISS, LangChain, le SDK Mistral, FastAPI et la présence du fichier de configuration. Aucun appel API payant n'est effectué.

## 11. Test du modèle génératif

```powershell
python scripts/test_mistral.py
```

Ce test vérifie la connexion à Mistral AI et la génération d'une réponse via LangChain. Il nécessite une clé API valide et un budget disponible. Il ne constitue pas encore un test de la chaîne RAG complète.

## 12. Test des embeddings

```powershell
python scripts/test_embeddings.py
```

Lors de la première exécution, le modèle Hugging Face est téléchargé et conservé dans le cache local. Le test vérifie la génération des embeddings, leurs 768 dimensions, leur normalisation, l'indexation FAISS, la recherche par similarité cosinus et la pertinence du premier résultat sur un exemple fictif.

## 13. Choix techniques

### Embeddings multilingues

Le modèle `intfloat/multilingual-e5-base` a été retenu pour sa capacité à représenter des textes multilingues, notamment en français. Il génère des vecteurs de 768 dimensions, normalisés L2 et stockés en float32. Les préfixes `passage:` pour les documents et `query:` pour les questions sont utilisés.

### Base vectorielle FAISS

FAISS est utilisé directement, sans dépendance fonctionnelle à `langchain-community`. L'index `IndexFlatIP` effectue une recherche exhaustive et exacte par produit scalaire. Avec des vecteurs normalisés, celui-ci correspond à la similarité cosinus. Ce choix est adapté au volume du POC et ne nécessite pas d'entraînement préalable de l'index.

### Modèle génératif Mistral

Le modèle `mistral-small-latest` est accessible via l'API Mistral et intégré à LangChain avec `ChatMistralAI`. Ce choix limite les ressources matérielles nécessaires localement. Son intégration dans la chaîne RAG reste à réaliser.

## 14. Premiers résultats expérimentaux

### Environnement

| Indicateur | Résultat |
|---|---|
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| Mistral SDK | 3.11.0 |
| LangChain Mistral | 1.2.0 |
| Validation globale | SUCCESS |

### Génération Mistral

| Indicateur | Résultat |
|---|---:|
| Temps de réponse | 0,75 seconde |
| Tokens en entrée | 33 |
| Tokens en sortie | 62 |
| Total des tokens | 95 |

### Recherche sémantique sur données fictives

Question : « Je cherche un concert à Nancy. »

| Résultat | Similarité cosinus |
|---|---:|
| Concert de musique classique à Nancy | 0,8735 |
| Concert de jazz à Nancy | 0,8657 |
| Festival de musique rock à Strasbourg | 0,8147 |

| Indicateur | Résultat |
|---|---:|
| Nombre de documents | 8 |
| Dimensions vectorielles | 768 |
| Temps de recherche | 20 ms |
| Precision@2 | 100 % |
| Precision@3 | 66,67 % |
| Recall@3 | 100 % |
| MRR | 1,00 |

Ces résultats reposent sur huit événements fictifs et une seule question. Ils ne constituent pas une évaluation représentative du système final.

## 15. Collecte et preprocessing — Étape 2

### Collecte

Le script `collect_events.py` interroge l'API Opendatasoft pour récupérer les événements du Grand Est dont la date de fin est comprise dans la période retenue ou postérieure à celle-ci. Les données brutes sont enregistrées dans `data/raw/events.json`.

### Nettoyage et structuration

Le script `preprocess_events.py` sélectionne les champs utiles, nettoie le HTML et les espaces, traite les valeurs manquantes, déduplique les identifiants, normalise les départements et vérifie les dates et le périmètre géographique. Il construit un texte documentaire par événement et conserve les informations structurées dans `data/processed/events.json`.

| Indicateur | Résultat observé |
|---|---:|
| Événements collectés | 19 857 |
| Colonnes brutes | 56 |
| Événements sans titre exclus | 80 |
| Anomalies temporelles exclues | 36 |
| Total exclu | 116 |
| Événements conservés | 19 741 |
| Taux de conservation | 99,42 % |
| Colonnes après traitement | 19 |
| Doublons d'identifiants | 0 |
| Titres ou textes vides | 0 |
| Dates restant à vérifier | 1 |

Les anomalies exclues correspondent à un événement daté de 2503 et à 35 événements partageant des horaires identiques au 1er janvier 2032. Ces règles sont des choix de nettoyage propres au jeu de données observé, et non des exigences OpenClassrooms. Le caractère erroné des dates de 2032 n'a pas été confirmé auprès des contributeurs. Un événement se terminant en 2043 reste signalé pour vérification.

## 16. Chunking et indexation FAISS — Étape 3

### Analyse des longueurs et découpage

Le script `analyze_text_lengths.py` mesure les longueurs avec le tokenizer E5. Sur les 19 741 événements, la longueur moyenne initiale est de 258,50 tokens et la longueur maximale de 1 914 tokens. Un découpage est nécessaire pour respecter la limite du modèle.

Le script `chunk_events.py` utilise `RecursiveCharacterTextSplitter` avec une mesure de longueur fondée sur le tokenizer.

| Indicateur | Valeur |
|---|---:|
| Taille cible des fragments | 400 tokens |
| Chevauchement cible | 50 tokens |
| Limite du modèle | 512 tokens |
| Événements | 19 741 |
| Chunks | 21 953 |
| Événements découpés | 1 206 |
| Événements non découpés | 18 535 |
| Taille maximale constatée (préfixe et tokens spéciaux inclus) | 453 tokens |
| Couverture des événements | 100 % |
| Temps de découpage observé | 25,98 secondes |

Pour les événements découpés, le titre et la ville sont ajoutés au contexte de chaque fragment, dans la limite de 80 tokens pour ce contexte. Le chevauchement est une cible et peut varier selon les séparateurs. Chaque chunk possède un identifiant unique et les métadonnées de son événement.

### Vectorisation des chunks

Le script `vectorize_chunks.py` produit un vecteur normalisé de 768 dimensions par chunk, avec le modèle E5 exécuté sur CPU. Les vecteurs et leurs identifiants sont enregistrés dans `chunk_embeddings.npy` et `chunk_embedding_ids.json`, dans le même ordre.

| Indicateur | Valeur |
|---|---:|
| Vecteurs | 21 953 |
| Dimensions | 768 |
| Type | float32 |
| Taille du fichier NumPy | 64,32 Mio |

Lors du développement, 18 535 vecteurs existants ont été réutilisés et 3 418 nouveaux vecteurs ont été calculés. Cette opération a pris 594,55 secondes au total. Ce temps ne correspond pas à une reconstruction complète. Le pipeline définitif a été simplifié : il vectorise directement les chunks, sans dépendre des anciens embeddings.

### Construction de l'index

Le script `build_faiss_index.py` vérifie les dimensions, la normalisation, les identifiants, l'ordre des vecteurs et la couverture des événements. Il construit puis sauvegarde l'index et ses métadonnées.

| Indicateur | Résultat |
|---|---:|
| Vecteurs indexés | 21 953 |
| Événements représentés | 19 741 |
| Taille de l'index | 64,32 Mio |
| Taille initiale des métadonnées | 40,22 Mio |
| Temps initial de construction et validation | 2,40 secondes |

- `vectorstore/faiss/index.faiss` : vecteurs indexés.
- `vectorstore/faiss/metadata.json` : textes et métadonnées dans l'ordre des vecteurs.

Les métadonnées comprennent notamment les identifiants, titres, descriptions, dates, villes, départements, lieux, conditions, statuts et URL. Les tailles des JSON ont pu évoluer légèrement après la suppression du champ temporaire de réutilisation.

### Retriever LangChain

`src/retriever.py` implémente `OpenAgendaRetriever`, qui hérite de `BaseRetriever`. Il vectorise la question, recherche les chunks similaires dans FAISS, récupère les métadonnées et déduplique les événements en conservant leur chunk le mieux classé parmi les candidats. Il retourne des objets `Document` LangChain avec leur score de similarité. Le nombre de résultats est configurable (`RETRIEVAL_TOP_K=5` par défaut).

### Tests de recherche sur les données réelles

```powershell
python -m scripts.test_retriever
```

| Question | Temps | Correspondance géographique stricte |
|---|---:|---:|
| Concerts à Nancy | 77,72 ms | 4/5 |
| Expositions à Strasbourg | 29,83 ms | 5/5 |
| Activités pour enfants à Metz | 28,46 ms | 3/5 |
| Randonnées dans les Vosges | 40,36 ms | 4/5 |
| Spectacles de théâtre à Reims | 32,25 ms | 5/5 |
| **Total / moyenne** | **41,72 ms** | **21/25 (84 %)** |

Les temps comprennent la vectorisation de la question et la recherche. Le chargement initial du retriever a pris 19,39 secondes. Les cinq recherches ont retourné 25 résultats au total. L'analyse géographique est manuelle et exploratoire.

### Limites identifiées

- La recherche sémantique seule ne garantit pas une localisation exacte.
- Au 8 décembre 2026, 24 des 25 résultats étaient terminés ; la recherche ne distingue pas encore strictement les intentions temporelles.
- La recherche de spectacles de théâtre à Reims a principalement retourné des ateliers et visites plutôt que des représentations.
- Le score cosinus n'est pas une probabilité de pertinence.
- La déduplication conserve un seul chunk par événement parmi les candidats récupérés.
- La reconstruction complète des embeddings est coûteuse en temps sur CPU.

Les filtres géographiques et temporels et l'évaluation sur un jeu annoté seront abordés lors des étapes suivantes. Les événements historiques restent conservés pour permettre les recherches rétrospectives.

## 17. Reconstruction des données et de l'index

Depuis la racine du projet, avec l'environnement virtuel activé et le fichier `.env` configuré :

```powershell
python scripts/collect_events.py
python scripts/preprocess_events.py
python scripts/chunk_events.py
python scripts/vectorize_chunks.py
python scripts/build_faiss_index.py
```

Scripts de diagnostic facultatifs :

```powershell
python scripts/analyze_events.py
python scripts/analyze_text_lengths.py
```

Les volumes et résultats peuvent varier selon la date de collecte et les mises à jour d'Open Agenda. La reconstruction complète avec le pipeline simplifié reste à valider ; les tests actuels ont été exécutés sur les fichiers générés existants.

## 18. Tests automatisés

Après génération des données et de l'index :

```powershell
python -m pytest tests/ -v
```

| Catégorie | Tests validés |
|---|---:|
| Preprocessing et validation des données | 27/27 |
| Chunking | 12/12 |
| Embeddings des chunks | 9/9 |
| Index FAISS | 15/15 |
| Retriever LangChain | 15/15 |
| **Total** | **78/78** |

Taux de réussite observé : 100 %.

Les tests comprennent des tests unitaires (notamment le retriever avec des embeddings simulés) et des tests d'intégration sur les données, les vecteurs et l'index. Une première suite de 89 tests a été validée avant la simplification du pipeline ; 11 tests associés à l'ancien mécanisme de vectorisation ont ensuite été supprimés. Ces tests techniques ne remplacent pas l'évaluation de la pertinence du RAG.

Pour conserver un rapport d'exécution :

```powershell
python -m pytest tests/ -v | Tee-Object -FilePath results/stage3_tests_final.txt
```

## 19. Sécurité

- Les clés API sont stockées dans les variables d'environnement.
- Le fichier `.env` et les environnements virtuels doivent être exclus de Git.
- Les données et index générés doivent être exclus du dépôt et reconstruits localement.
- Aucun secret ne doit être inscrit dans le code source.

## 20. Feuille de route

- [x] Configuration de l'environnement Python et installation des dépendances
- [x] Validation de PyTorch, FAISS et LangChain
- [x] Validation de Mistral AI et des embeddings Hugging Face
- [x] Script de validation de l'environnement
- [ ] Validation complète de la reproductibilité
- [x] Collecte des données Open Agenda
- [x] Nettoyage et préparation des données
- [x] Construction de la base documentaire et découpage en chunks
- [x] Vectorisation des chunks
- [x] Construction et persistance de l'index FAISS
- [x] Développement du retriever LangChain
- [x] Tests exploratoires de recherche sémantique
- [x] Tests automatisés des étapes 2 et 3
- [ ] Construction de la chaîne RAG
- [ ] Développement de l'API REST
- [ ] Constitution du jeu de questions-réponses annoté
- [ ] Tests automatisés de la chaîne RAG et de l'API
- [ ] Évaluation automatisée
- [ ] Optimisation du système
- [ ] Conteneurisation Docker
- [ ] Documentation technique finale
- [ ] Préparation de la soutenance

## 21. Auteur

Alexandre Brochet

Projet réalisé dans le cadre d'une formation OpenClassrooms.
