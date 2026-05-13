"""Utilitaires partagés : lecture des fichiers, tables de rangs, scores de Borda,
vérification de stabilité et affichage."""

from __future__ import annotations


NOMS_PARCOURS = ["AI2D", "BIM", "CCA", "IMA", "MIND", "QI", "RES", "SAR", "SESI", "STL"]


# ---------------------------------------------------------------------------
# Lecture des fichiers de préférences
# ---------------------------------------------------------------------------

def lire_preferences_etudiants(chemin: str) -> tuple[list[list[int]], list[str]]:
    """
    Lit un fichier de préférences étudiants (format PrefEtu).

    Format du fichier ::

        n
        id  nom  parc0  parc1  ...   (indices de parcours 0-indexés, du plus au moins préféré)
        ...

    Paramètres
    ----------
    chemin : str
        Chemin vers le fichier de préférences.

    Retour
    ------
    CE : list[list[int]]
        CE[i] = liste ordonnée des indices de parcours pour l'étudiant i (meilleur en premier).
    noms_etudiants : list[str]
        Noms des étudiants dans l'ordre des indices.

    Complexité
    ----------
    O(n × m) où n = nombre d'étudiants, m = nombre de parcours.
    """
    with open(chemin, "r", encoding="utf-8-sig") as f:
        lignes = f.readlines()
    n = int(lignes[0].strip())
    CE, noms = [], []
    for i in range(1, n + 1):
        tokens = lignes[i].strip().split()
        noms.append(tokens[1])
        CE.append([int(x) for x in tokens[2:]])
    return CE, noms


def lire_preferences_parcours(chemin: str) -> tuple[list[list[int]], list[int], list[str]]:
    """
    Lit un fichier de préférences parcours (format PrefSpe).

    Format du fichier ::

        NbEtu  n
        Cap    cap0  cap1  ...
        id  nom  etu0  etu1  ...   (indices d'étudiants 0-indexés, du plus au moins préféré)
        ...

    Paramètres
    ----------
    chemin : str
        Chemin vers le fichier de préférences.

    Retour
    ------
    CP : list[list[int]]
        CP[j] = liste ordonnée des indices d'étudiants pour le parcours j (meilleur en premier).
    capacites : list[int]
        capacites[j] = nombre maximum d'étudiants acceptés par le parcours j.
    noms_parcours : list[str]
        Noms des parcours dans l'ordre des indices.

    Complexité
    ----------
    O(n × m).
    """
    with open(chemin, "r", encoding="utf-8-sig") as f:
        lignes = f.readlines()
    capacites = [int(x) for x in lignes[1].strip().split()[1:]]
    m = len(capacites)
    CP, noms = [], []
    for j in range(2, 2 + m):
        tokens = lignes[j].strip().split()
        noms.append(tokens[1])
        CP.append([int(x) for x in tokens[2:]])
    return CP, capacites, noms


# ---------------------------------------------------------------------------
# Précalcul des tables de rangs
# ---------------------------------------------------------------------------

def construire_rangs_parcours(CP: list[list[int]], n: int) -> list[dict[int, int]]:
    """
    Précalcule la table des rangs des étudiants dans chaque parcours.

    Paramètres
    ----------
    CP : list[list[int]]
        Listes de préférences des parcours.
    n : int
        Nombre d'étudiants (inutilisé, conservé par symétrie d'interface).

    Retour
    ------
    rangs : list[dict[int, int]]
        rangs[j][i] = rang de l'étudiant i dans la liste du parcours j (0 = plus préféré).

    Complexité
    ----------
    O(n × m) à la construction ; O(1) par consultation.
    """
    return [{etu: rang for rang, etu in enumerate(cp)} for cp in CP]


def construire_rangs_etudiants(CE: list[list[int]], m: int) -> list[dict[int, int]]:
    """
    Précalcule la table des rangs des parcours dans les préférences de chaque étudiant.

    Paramètres
    ----------
    CE : list[list[int]]
        Listes de préférences des étudiants.
    m : int
        Nombre de parcours (inutilisé, conservé par symétrie d'interface).

    Retour
    ------
    rangs : list[dict[int, int]]
        rangs[i][j] = rang du parcours j dans la liste de l'étudiant i (0 = plus préféré).

    Complexité
    ----------
    O(n × m) à la construction ; O(1) par consultation.
    """
    return [{parc: rang for rang, parc in enumerate(ce)} for ce in CE]


# ---------------------------------------------------------------------------
# Scores de Borda
# ---------------------------------------------------------------------------

def borda_etudiant(i: int, j: int, CE: list[list[int]], m: int) -> int:
    """
    Score de Borda de l'étudiant i pour le parcours j.

    Score = m − 1 − rang(j dans CE[i]).  Premier choix → m−1, dernier → 0.

    Paramètres
    ----------
    i : int
        Indice de l'étudiant.
    j : int
        Indice du parcours.
    CE : list[list[int]]
        Listes de préférences des étudiants.
    m : int
        Nombre de parcours.

    Retour
    ------
    int
        Score de Borda dans [0, m−1].

    Complexité
    ----------
    O(m) parcours linéaire.
    """
    for rang, parc in enumerate(CE[i]):
        if parc == j:
            return m - 1 - rang
    return 0


def borda_parcours(j: int, i: int, CP: list[list[int]], n: int) -> int:
    """
    Score de Borda du parcours j pour l'étudiant i.

    Score = n − 1 − rang(i dans CP[j]).  Étudiant le plus préféré → n−1.

    Paramètres
    ----------
    j : int
        Indice du parcours.
    i : int
        Indice de l'étudiant.
    CP : list[list[int]]
        Listes de préférences des parcours.
    n : int
        Nombre d'étudiants.

    Retour
    ------
    int
        Score de Borda dans [0, n−1].

    Complexité
    ----------
    O(n) parcours linéaire.
    """
    for rang, etu in enumerate(CP[j]):
        if etu == i:
            return n - 1 - rang
    return 0


def calculer_utilites_etudiants(
    affectation: list[int], CE: list[list[int]], m: int
) -> list[int]:
    """
    Calcule le score de Borda de chaque étudiant pour une affectation donnée.

    Paramètres
    ----------
    affectation : list[int]
        affectation[i] = indice du parcours de l'étudiant i, ou -1 si non affecté.
    CE : list[list[int]]
        Listes de préférences des étudiants.
    m : int
        Nombre de parcours.

    Retour
    ------
    utilites : list[int]
        utilites[i] = score de Borda de l'étudiant i (0 si non affecté).

    Complexité
    ----------
    O(n × m).
    """
    rangs = construire_rangs_etudiants(CE, m)
    return [
        (0 if j == -1 else m - 1 - rangs[i][j])
        for i, j in enumerate(affectation)
    ]


def calculer_utilite_totale_parcours(
    affectation: list[int], CP: list[list[int]], n: int, m: int  # noqa: ARG001
) -> int:
    """
    Calcule l'utilité de Borda totale de tous les parcours sur leurs étudiants affectés.

    Paramètres
    ----------
    affectation : list[int]
        affectation[i] = indice du parcours, ou -1.
    CP : list[list[int]]
        Listes de préférences des parcours.
    n : int
        Nombre d'étudiants.
    m : int
        Nombre de parcours (inutilisé, conservé par symétrie d'interface).

    Retour
    ------
    int
        Somme des scores de Borda sur tous les couples (parcours, étudiant affecté).

    Complexité
    ----------
    O(n × m).
    """
    rangs_p = construire_rangs_parcours(CP, n)
    return sum(
        n - 1 - rangs_p[j][i]
        for i, j in enumerate(affectation)
        if j != -1
    )


# ---------------------------------------------------------------------------
# Vérification de stabilité
# ---------------------------------------------------------------------------

def trouver_paires_instables(
    affectation: list[int],
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
) -> list[tuple[int, int]]:
    """
    Retourne toutes les paires instables (étudiant, parcours) d'une affectation.

    Une paire (i, j) bloque l'appariement si :

    * l'étudiant i n'est pas affecté au parcours j,
    * i préfère strictement j à son affectation actuelle,
    * j a une place libre, ou j préfère strictement i à son étudiant actuel le moins bien classé.

    Paramètres
    ----------
    affectation : list[int]
        Affectation courante (−1 = non affecté).
    CE : list[list[int]]
        Préférences des étudiants.
    CP : list[list[int]]
        Préférences des parcours.
    capacites : list[int]
        Capacités maximales par parcours.

    Retour
    ------
    list[tuple[int, int]]
        Liste de toutes les paires (indice_étudiant, indice_parcours) instables.

    Complexité
    ----------
    O(n × m) grâce aux tables de rangs précalculées.
    """
    n, m = len(CE), len(CP)
    rangs_e = construire_rangs_etudiants(CE, m)
    rangs_p = construire_rangs_parcours(CP, n)

    # étudiants affectés à chaque parcours
    affectes_a: dict[int, list[int]] = {}
    for i, j in enumerate(affectation):
        if j != -1:
            affectes_a.setdefault(j, []).append(i)

    # rang du moins préféré parmi les étudiants actuellement affectés à chaque parcours
    rang_pire: dict[int, int] = {
        j: (max(rangs_p[j][i] for i in affectes_a[j]) if affectes_a.get(j) else -1)
        for j in range(m)
    }

    instables = []
    for i in range(n):
        cur = affectation[i]
        rang_cur = rangs_e[i][cur] if cur != -1 else float("inf")
        for j in range(m):
            if j == cur:
                continue
            if rangs_e[i][j] >= rang_cur:
                continue  # i ne préfère pas j à son affectation actuelle
            nb = len(affectes_a.get(j, []))
            if nb < capacites[j] or rangs_p[j][i] < rang_pire[j]:
                instables.append((i, j))
    return instables


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def afficher_affectation(
    affectation: list[int],
    noms_etudiants: list[str],
    noms_parcours: list[str],
    titre: str = "Affectation",
) -> None:
    """
    Affiche l'affectation regroupée par parcours.

    Paramètres
    ----------
    affectation : list[int]
        affectation[i] = indice du parcours de l'étudiant i, ou -1.
    noms_etudiants : list[str]
        Noms lisibles des étudiants.
    noms_parcours : list[str]
        Noms lisibles des parcours.
    titre : str
        Texte d'en-tête affiché au-dessus du tableau.
    """
    print(f"\n{'='*60}")
    print(f"  {titre}")
    print(f"{'='*60}")
    par_parcours: dict[int, list[int]] = {}
    for i, j in enumerate(affectation):
        if j != -1:
            par_parcours.setdefault(j, []).append(i)
    for j in sorted(par_parcours):
        noms = [noms_etudiants[i] for i in par_parcours[j]]
        print(f"  {noms_parcours[j]:6s}: {', '.join(noms)}")
    non_affectes = [noms_etudiants[i] for i, j in enumerate(affectation) if j == -1]
    if non_affectes:
        print(f"  Non affectés : {', '.join(non_affectes)}")
    print(f"{'='*60}")
