"""
RagLLM - Recherche lexicale complementaire a FAISS.
"""

import re

from src.filters import normalize_text


LEXICAL_WEIGHT = 0.10


STOP_WORDS = set("""
a au aux avec ce ces cet cette
dans de des du d en et est
il ils je j la le les l leur
leurs lui ma mes moi mon ne
nos notre nous on ou par pas
pour qu que quel quelle quelles
quels qui s sa se ses son sur
ta te tes toi ton tu un une
vos votre vous y

cherche chercher recherche
rechercher trouve trouver
propose proposer recommande
recommander voudrais souhaite
souhaiter savoir peux peut
pouvez faire avoir

prevu prevus prevue prevues
prochain prochaine prochaines prochains
prochainement venir avenir
passe passes passee passees
lieu eu ont sont ete
deroule deroules deroulee deroulees
historique deja

aujourd hui demain apres
week end semaine semaines
mois an annee annees
janvier fevrier mars avril mai juin
juillet aout septembre octobre
novembre decembre

evenement evenements
sortie sorties activite activites
grand est
""".split())


def normalize_word(word: str) -> str:
    """
    Normalisation simple du singulier et du pluriel.
    """

    if len(word) > 4 and word.endswith("s"):
        return word[:-1]

    return word


def extract_keywords(question: str, filters) -> list[str]:
    """
    Extrait les mots significatifs de la question.
    """

    text = normalize_text(question)

    locations = (
        filters.cities
        + filters.departments
        + ["grand est"]
    )

    # Supprimer les localisations detectees.

    for location in sorted(
        locations,
        key=len,
        reverse=True
    ):

        pattern = (
            r"\b"
            + re.escape(location)
            + r"\b"
        )

        text = re.sub(pattern, " ", text)

    words = text.split()

    keywords = []

    for word in words:

        if word in STOP_WORDS:
            continue

        if len(word) < 3:
            continue

        if not word.isalpha():
            continue

        keywords.append(normalize_word(word))

    return list(dict.fromkeys(keywords))


def lexical_score(
    text: str,
    keywords: list[str]
) -> float:
    """
    Calcule la proportion de mots-cles retrouves.

    Score compris entre 0 et 1.
    """

    if not keywords:
        return 0.0

    words = {
        normalize_word(word)
        for word in normalize_text(text).split()
    }

    matches = sum(
        keyword in words
        for keyword in keywords
    )

    return matches / len(keywords)


def hybrid_score(
    semantic_score: float,
    keyword_score: float,
    weight: float = LEXICAL_WEIGHT
) -> float:
    """
    Combine les scores semantique et lexical.
    """

    return semantic_score + weight * keyword_score