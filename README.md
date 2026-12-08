
# RagLLM — Puls-Events

## 1. Présentation du projet

Ce projet est réalisé dans le cadre d'une formation OpenClassrooms.

Il consiste à développer une preuve de concept (POC) d'un assistant
conversationnel intelligent permettant aux utilisateurs de rechercher
des événements culturels, sportifs et associatifs à partir de
questions formulées en langage naturel.

Le système repose sur une architecture RAG
(Retrieval-Augmented Generation), combinant une recherche
sémantique dans une base documentaire et un modèle de langage
génératif.

## 2. Objectifs

- Collecter des événements depuis Open Agenda.
- Nettoyer et structurer les données collectées.
- Transformer les documents en embeddings.
- Indexer les vecteurs dans une base FAISS.
- Rechercher les événements pertinents.
- Générer des réponses contextualisées avec Mistral AI.
- Exposer les fonctionnalités via une API REST.
- Évaluer la pertinence et les performances du système.
- Conteneuriser l'application avec Docker.

## 3. Périmètre géographique

Le périmètre géographique retenu pour cette preuve de concept
est la région Grand Est.

Source des données :

https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/

## 4. Architecture technique

Le système repose sur les composants suivants :

| Composant | Technologie |
|---|---|
| Langage | Python 3.12 |
| Orchestration RAG | LangChain |
| Modèle génératif | Mistral AI |
| Modèle LLM | mistral-small-latest |
| Embeddings | intfloat/multilingual-e5-base |
| Moteur de calcul | PyTorch CPU |
| Base vectorielle | FAISS |
| Similarité | Cosinus |
| API REST | FastAPI |
| Serveur ASGI | Uvicorn |
| Tests automatisés | Pytest |
| Conteneurisation prévue | Docker |
| Gestion de versions | Git |

## 5. Fonctionnement général

    Open Agenda
        |
        v
    Collecte des événements
        |
        v
    Nettoyage et structuration
        |
        v
    Documents LangChain
        |
        v
    Embeddings Hugging Face
        |
        v
    Index vectoriel FAISS
        |
        v
    Recherche des documents pertinents
        |
        v
    Construction du contexte
        |
        v
    Mistral AI
        |
        v
    Réponse contextualisée

## 6. Organisation du projet

    RagLLM/
    ├── api/
    ├── src/
    ├── scripts/
    │   ├── check_environment.py
    │   ├── test_embeddings.py
    │   └── test_mistral.py
    ├── data/
    │   ├── raw/
    │   ├── processed/
    │   └── evaluation/
    ├── vectorstore/
    │   └── faiss/
    ├── tests/
    ├── docs/
    ├── results/
    ├── .env.example
    ├── .gitignore
    ├── requirements.txt
    ├── requirements.lock.txt
    └── README.md

Cette organisation sera complétée au cours du développement.

## 7. Prérequis

- Python 3.12
- Git
- Une connexion Internet
- Une clé API Mistral AI
- Un accès API Mistral avec un budget actif
- Un espace disque suffisant pour les dépendances
  et le modèle d'embedding

Aucun GPU n'est nécessaire pour cette preuve de concept.

## 8. Installation sous Windows

### Création de l'environnement virtuel

    py -3.12 -m venv .venv

### Activation

    .\.venv\Scripts\Activate.ps1

### Mise à jour de pip

    python -m pip install --upgrade pip setuptools wheel

### Installation des dépendances

    python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu

Le fichier requirements.lock.txt correspond à l'environnement
Windows utilisé pendant le développement.

La compatibilité Linux sera validée lors de la conteneurisation.

## 9. Configuration

Créer le fichier .env à partir du modèle fourni :

    Copy-Item .env.example .env

Renseigner ensuite la clé API Mistral :

    MISTRAL_API_KEY=votre_cle_api

Le fichier .env ne doit jamais être publié dans le dépôt Git.

## 10. Validation de l'environnement

Exécuter :

    python scripts/check_environment.py

Ce script vérifie notamment :

- La version de Python.
- La présence des dépendances.
- Le fonctionnement de PyTorch.
- L'indexation et la recherche FAISS.
- Les composants LangChain.
- Le SDK Mistral.
- L'initialisation de FastAPI.
- La présence du fichier de configuration.

Aucun appel API payant n'est effectué par ce script.

## 11. Test du modèle génératif

    python scripts/test_mistral.py

Ce test vérifie la connexion à Mistral AI et la génération
d'une réponse via LangChain.

Il nécessite une clé API valide et un budget disponible.

## 12. Test des embeddings

    python scripts/test_embeddings.py

Lors de la première exécution, le modèle Hugging Face
est automatiquement téléchargé et conservé dans le cache local.

Le test vérifie :

- La génération des embeddings.
- Les 768 dimensions du modèle.
- La normalisation des vecteurs.
- L'indexation FAISS.
- La recherche par similarité cosinus.
- La pertinence du premier résultat.

## 13. Choix techniques

### Embeddings multilingues

Le modèle intfloat/multilingual-e5-base a été retenu pour
sa capacité à représenter des textes dans plusieurs langues,
notamment le français.

Il génère des vecteurs de 768 dimensions.

Les préfixes recommandés par le modèle sont utilisés :

- passage: pour les documents.
- query: pour les questions.

### Base vectorielle FAISS

FAISS est utilisé directement, sans dépendance à
langchain-community.

L'index IndexFlatIP est associé à des vecteurs normalisés
afin de calculer la similarité cosinus.

### Modèle génératif Mistral

Le modèle mistral-small-latest est utilisé via l'API Mistral
et intégré à LangChain avec ChatMistralAI.

Ce choix permet de limiter les ressources matérielles
nécessaires à l'exécution locale.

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

### Recherche sémantique

Question : Je cherche un concert à Nancy.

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

Ces résultats sont préliminaires et reposent sur huit
événements fictifs et une seule question.

Ils ne constituent pas une évaluation représentative
des performances finales du système RAG.

## 15. Sécurité

- Les clés API sont stockées dans les variables d'environnement.
- Le fichier .env est exclu du dépôt Git.
- Les environnements virtuels sont exclus du dépôt Git.
- Les données et index générés pourront être reconstruits.
- Aucun secret ne doit être inscrit dans le code source.

## 16. Feuille de route

- [x] Configuration de l'environnement Python
- [x] Installation des dépendances
- [x] Validation de PyTorch
- [x] Validation de FAISS
- [x] Validation de LangChain
- [x] Validation de Mistral AI
- [x] Validation des embeddings Hugging Face
- [x] Test de recherche sémantique
- [x] Script de validation de l'environnement
- [ ] Validation de la reproductibilité
- [ ] Collecte des données Open Agenda
- [ ] Nettoyage et préparation des données
- [ ] Construction de la base documentaire
- [ ] Vectorisation des documents
- [ ] Persistance de l'index FAISS
- [ ] Développement du retriever
- [ ] Construction de la chaîne RAG
- [ ] Développement de l'API REST
- [ ] Constitution du jeu de questions-réponses
- [ ] Tests unitaires
- [ ] Évaluation automatisée
- [ ] Optimisation du système
- [ ] Conteneurisation Docker
- [ ] Documentation technique finale
- [ ] Préparation de la soutenance

## 17. Auteur

Alexandre Brochet

Projet réalisé dans le cadre d'une formation OpenClassrooms.


### Résultats des tests

- Tests de preprocessing et de validation des données : 27/27
- Tests de validation des embeddings : 9/9
- Total : 36/36
- Taux de réussite : 100 %