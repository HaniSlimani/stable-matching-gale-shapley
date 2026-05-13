"""Formulations PLNE pour l'affectation stable étudiants–parcours (Q11–Q15).

Utilise Gurobi s'il est disponible, sinon PuLP/CBC.
"""

from __future__ import annotations

try:
    import gurobipy as gp
    from gurobipy import GRB
    _SOLVEUR = "gurobi"
except ImportError:
    import pulp
    _SOLVEUR = "pulp"

from src.utils import (
    borda_etudiant,
    borda_parcours,
    calculer_utilites_etudiants,
    calculer_utilite_totale_parcours,
    trouver_paires_instables,
    afficher_affectation,
)


def _solveur_actif() -> str:
    """Retourne le nom du solveur utilisé ('gurobi' ou 'pulp')."""
    return _SOLVEUR


# ---------------------------------------------------------------------------
# Q11 — Équité : maximiser l'utilité minimale des étudiants
# ---------------------------------------------------------------------------

def resoudre_equite(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
    noms_etudiants: list[str],
    noms_parcours: list[str],
    verbose: bool = True,
) -> list[int] | None:
    """
    PLNE (Q11) : maximise l'utilité du moins bien loti des étudiants.

    Formulation
    -----------
    Variables :
        x[i][j] ∈ {0,1}  — 1 si l'étudiant i est affecté au parcours j
        z ≥ 0             — utilité minimale (objectif)

    Objectif : maximiser z

    Contraintes :
        (C1) ∀i :  Σ_j x[i][j] = 1                      (chaque étudiant dans exactement un parcours)
        (C2) ∀j :  Σ_i x[i][j] ≤ cap[j]                (respect des capacités)
        (C3) ∀i :  Σ_j u(i,j)·x[i][j] ≥ z              (z ≤ utilité de chaque étudiant)

    où u(i,j) = m−1−rang(j dans CE[i])  (score de Borda).

    Paramètres
    ----------
    CE, CP : list[list[int]]
        Préférences des étudiants et des parcours.
    capacites : list[int]
        Capacités maximales par parcours.
    noms_etudiants, noms_parcours : list[str]
        Étiquettes pour l'affichage.
    verbose : bool
        Affiche l'affectation et les statistiques si True.

    Retour
    ------
    affectation : list[int] ou None
        Affectation optimale, ou None si infaisable.

    Complexité
    ----------
    NP-difficile en général (variables binaires) ; tractable pour n ≤ ~50, m ≤ 10.
    """
    n, m = len(CE), len(CP)
    u = [[borda_etudiant(i, j, CE, m) for j in range(m)] for i in range(n)]

    if verbose:
        print("\n" + "="*60)
        print("  Q11 — PLNE : Maximiser l'utilité minimale (équité)")
        print("="*60)

    if _SOLVEUR == "gurobi":
        modele = gp.Model("Q11_equite")
        modele.setParam("OutputFlag", 0)
        x = modele.addVars(n, m, vtype=GRB.BINARY, name="x")
        z = modele.addVar(lb=0, ub=m - 1, name="z")
        modele.setObjective(z, GRB.MAXIMIZE)
        for i in range(n):
            modele.addConstr(gp.quicksum(x[i, j] for j in range(m)) == 1)
        for j in range(m):
            modele.addConstr(gp.quicksum(x[i, j] for i in range(n)) <= capacites[j])
        for i in range(n):
            modele.addConstr(gp.quicksum(u[i][j] * x[i, j] for j in range(m)) >= z)
        modele.optimize()
        if modele.Status != GRB.OPTIMAL:
            print("  Aucune solution optimale trouvée.")
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if x[i, j].X > 0.5:
                    affectation[i] = j
        z_val = z.X
    else:
        prob = pulp.LpProblem("Q11_equite", pulp.LpMaximize)
        x = [[pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for j in range(m)] for i in range(n)]
        z = pulp.LpVariable("z", lowBound=0, upBound=m - 1)
        prob += z
        for i in range(n):
            prob += pulp.lpSum(x[i][j] for j in range(m)) == 1
        for j in range(m):
            prob += pulp.lpSum(x[i][j] for i in range(n)) <= capacites[j]
        for i in range(n):
            prob += pulp.lpSum(u[i][j] * x[i][j] for j in range(m)) >= z
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.LpStatus[prob.status] != "Optimal":
            print("  Aucune solution optimale trouvée.")
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if pulp.value(x[i][j]) > 0.5:
                    affectation[i] = j
        z_val = pulp.value(z)

    if verbose:
        afficher_affectation(affectation, noms_etudiants, noms_parcours, "Q11 — Solution équité")
        utilites = calculer_utilites_etudiants(affectation, CE, m)
        print(f"  Utilité minimale (z*) : {z_val:.1f}")
        print(f"  Utilité moyenne       : {sum(utilites)/n:.2f}")
        print(f"  Utilité totale        : {sum(utilites)}")
        print(f"  Paires instables      : {len(trouver_paires_instables(affectation, CE, CP, capacites))}")

    return affectation


# ---------------------------------------------------------------------------
# Q12 — Efficacité : maximiser la somme des utilités bilatérales
# ---------------------------------------------------------------------------

def resoudre_efficacite(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
    noms_etudiants: list[str],
    noms_parcours: list[str],
    verbose: bool = True,
) -> list[int] | None:
    """
    PLNE (Q12) : maximise la somme des utilités de Borda des étudiants et des parcours.

    Formulation
    -----------
    Variables : x[i][j] ∈ {0,1}

    Objectif : maximiser  Σ_{i,j} [u_etu(i,j) + u_parc(j,i)] · x[i][j]

        u_etu(i,j)  = m−1 − rang(j dans CE[i])
        u_parc(j,i) = n−1 − rang(i dans CP[j])

    Contraintes : (C1) et (C2) identiques à Q11.

    Paramètres
    ----------
    CE, CP : list[list[int]]
        Préférences des étudiants et des parcours.
    capacites : list[int]
        Capacités maximales par parcours.
    noms_etudiants, noms_parcours : list[str]
        Étiquettes pour l'affichage.
    verbose : bool
        Affiche les résultats si True.

    Retour
    ------
    affectation : list[int] ou None

    Complexité
    ----------
    NP-difficile (PLNE binaire) ; rapide en pratique pour n ≤ ~50, m ≤ 10.
    """
    n, m = len(CE), len(CP)
    u = [
        [borda_etudiant(i, j, CE, m) + borda_parcours(j, i, CP, n) for j in range(m)]
        for i in range(n)
    ]

    if verbose:
        print("\n" + "="*60)
        print("  Q12 — PLNE : Maximiser la somme des utilités (efficacité)")
        print("="*60)

    if _SOLVEUR == "gurobi":
        modele = gp.Model("Q12_efficacite")
        modele.setParam("OutputFlag", 0)
        x = modele.addVars(n, m, vtype=GRB.BINARY, name="x")
        modele.setObjective(
            gp.quicksum(u[i][j] * x[i, j] for i in range(n) for j in range(m)),
            GRB.MAXIMIZE,
        )
        for i in range(n):
            modele.addConstr(gp.quicksum(x[i, j] for j in range(m)) == 1)
        for j in range(m):
            modele.addConstr(gp.quicksum(x[i, j] for i in range(n)) <= capacites[j])
        modele.optimize()
        if modele.Status != GRB.OPTIMAL:
            print("  Aucune solution optimale trouvée.")
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if x[i, j].X > 0.5:
                    affectation[i] = j
    else:
        prob = pulp.LpProblem("Q12_efficacite", pulp.LpMaximize)
        x = [[pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for j in range(m)] for i in range(n)]
        prob += pulp.lpSum(u[i][j] * x[i][j] for i in range(n) for j in range(m))
        for i in range(n):
            prob += pulp.lpSum(x[i][j] for j in range(m)) == 1
        for j in range(m):
            prob += pulp.lpSum(x[i][j] for i in range(n)) <= capacites[j]
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.LpStatus[prob.status] != "Optimal":
            print("  Aucune solution optimale trouvée.")
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if pulp.value(x[i][j]) > 0.5:
                    affectation[i] = j

    if verbose:
        afficher_affectation(affectation, noms_etudiants, noms_parcours, "Q12 — Solution efficacité")
        utilites_etu = calculer_utilites_etudiants(affectation, CE, m)
        utilite_parc = calculer_utilite_totale_parcours(affectation, CP, n, m)
        print(f"  Utilité totale étudiants   : {sum(utilites_etu)}")
        print(f"  Utilité moyenne étudiants  : {sum(utilites_etu)/n:.2f}")
        print(f"  Utilité minimale étudiants : {min(utilites_etu)}")
        print(f"  Utilité totale parcours    : {utilite_parc}")
        print(f"  Paires instables           : {len(trouver_paires_instables(affectation, CE, CP, capacites))}")

    return affectation


# ---------------------------------------------------------------------------
# Q13 — Contrainte top-k : chaque étudiant obtient un de ses k meilleurs vœux
# ---------------------------------------------------------------------------

def resoudre_top_k(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
    k: int,
    noms_etudiants: list[str],
    noms_parcours: list[str],
    verbose: bool = True,
) -> list[int] | None:
    """
    PLNE (Q13) : maximise l'utilité bilatérale sous contrainte top-k.

    Formulation
    -----------
    Même objectif que Q12, avec une contrainte supplémentaire :

        (C3) ∀i :  Σ_j u_etu(i,j)·x[i][j] ≥ m − k

    Cela force chaque étudiant à obtenir un de ses k meilleurs parcours car
    u_etu(i,j) ≥ m−k  ⟺  rang(j dans CE[i]) ≤ k−1.

    Paramètres
    ----------
    CE, CP : list[list[int]]
        Préférences des étudiants et des parcours.
    capacites : list[int]
        Capacités maximales par parcours.
    k : int
        Garantie top-k : chaque étudiant obtient l'un de ses k meilleurs vœux.
    noms_etudiants, noms_parcours : list[str]
        Étiquettes pour l'affichage.
    verbose : bool
        Affiche les résultats si True.

    Retour
    ------
    affectation : list[int] ou None
        Affectation optimale, ou None si infaisable pour ce k.

    Complexité
    ----------
    NP-difficile (PLNE binaire).
    """
    n, m = len(CE), len(CP)
    u_etu = [[borda_etudiant(i, j, CE, m) for j in range(m)] for i in range(n)]
    u_tot = [
        [borda_etudiant(i, j, CE, m) + borda_parcours(j, i, CP, n) for j in range(m)]
        for i in range(n)
    ]
    seuil = m - k  # seuil de Borda équivalent à la contrainte top-k

    if _SOLVEUR == "gurobi":
        modele = gp.Model(f"Q13_k{k}")
        modele.setParam("OutputFlag", 0)
        x = modele.addVars(n, m, vtype=GRB.BINARY, name="x")
        modele.setObjective(
            gp.quicksum(u_tot[i][j] * x[i, j] for i in range(n) for j in range(m)),
            GRB.MAXIMIZE,
        )
        for i in range(n):
            modele.addConstr(gp.quicksum(x[i, j] for j in range(m)) == 1)
        for j in range(m):
            modele.addConstr(gp.quicksum(x[i, j] for i in range(n)) <= capacites[j])
        for i in range(n):
            # chaque étudiant doit obtenir l'un de ses k premiers vœux
            modele.addConstr(gp.quicksum(u_etu[i][j] * x[i, j] for j in range(m)) >= seuil)
        modele.optimize()
        if modele.Status != GRB.OPTIMAL:
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if x[i, j].X > 0.5:
                    affectation[i] = j
    else:
        prob = pulp.LpProblem(f"Q13_k{k}", pulp.LpMaximize)
        x = [[pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for j in range(m)] for i in range(n)]
        prob += pulp.lpSum(u_tot[i][j] * x[i][j] for i in range(n) for j in range(m))
        for i in range(n):
            prob += pulp.lpSum(x[i][j] for j in range(m)) == 1
        for j in range(m):
            prob += pulp.lpSum(x[i][j] for i in range(n)) <= capacites[j]
        for i in range(n):
            # chaque étudiant doit obtenir l'un de ses k premiers vœux
            prob += pulp.lpSum(u_etu[i][j] * x[i][j] for j in range(m)) >= seuil
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.LpStatus[prob.status] != "Optimal":
            return None
        affectation = [-1] * n
        for i in range(n):
            for j in range(m):
                if pulp.value(x[i][j]) > 0.5:
                    affectation[i] = j

    if verbose:
        afficher_affectation(affectation, noms_etudiants, noms_parcours, f"Q13 — Solution top-{k}")
        utilites = calculer_utilites_etudiants(affectation, CE, m)
        print(f"  Utilité minimale étudiants : {min(utilites)}")
        print(f"  Utilité moyenne étudiants  : {sum(utilites)/n:.2f}")
        print(f"  Paires instables           : {len(trouver_paires_instables(affectation, CE, CP, capacites))}")

    return affectation


# ---------------------------------------------------------------------------
# Q14 — Trouver le plus petit k permettant un mariage parfait
# ---------------------------------------------------------------------------

def trouver_k_minimal(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
    noms_etudiants: list[str],
    noms_parcours: list[str],
) -> tuple[int | None, list[int] | None]:
    """
    Recherche le plus petit k pour lequel Q13 admet un mariage parfait.

    Un mariage parfait affecte chaque étudiant à l'un de ses k premiers vœux.
    On teste k = 1, 2, … jusqu'au premier succès.

    Paramètres
    ----------
    CE, CP : list[list[int]]
        Préférences des étudiants et des parcours.
    capacites : list[int]
        Capacités maximales par parcours.
    noms_etudiants, noms_parcours : list[str]
        Étiquettes pour l'affichage.

    Retour
    ------
    k_min : int ou None
        Plus petit k faisable, ou None si aucun mariage parfait n'existe.
    affectation : list[int] ou None
        Affectation optimale correspondante.

    Complexité
    ----------
    O(m) résolutions de PLNE, chacune NP-difficile ; tractable pour m ≤ 10.
    """
    n, m = len(CE), len(CP)
    print("\n" + "="*60)
    print("  Q14 — Recherche du k minimal pour un mariage parfait")
    print("="*60)

    for k in range(1, m + 1):
        aff = resoudre_top_k(CE, CP, capacites, k, noms_etudiants, noms_parcours, verbose=False)
        parfait = aff is not None and all(j != -1 for j in aff)
        print(f"  k={k} : {'MARIAGE PARFAIT' if parfait else 'infaisable ou incomplet'}")
        if parfait:
            print(f"\n  k minimal = {k}")
            afficher_affectation(aff, noms_etudiants, noms_parcours, f"Q14 — Solution optimale (k={k})")
            utilites = calculer_utilites_etudiants(aff, CE, m)
            print(f"  Utilité minimale étudiants : {min(utilites)}")
            print(f"  Utilité moyenne étudiants  : {sum(utilites)/n:.2f}")
            print(f"  Paires instables           : {len(trouver_paires_instables(aff, CE, CP, capacites))}")
            return k, aff

    print("  Aucun mariage parfait trouvé.")
    return None, None


# ---------------------------------------------------------------------------
# Q15 — Tableau comparatif de toutes les solutions
# ---------------------------------------------------------------------------

def afficher_tableau_comparatif(
    solutions: dict[str, list[int] | None],
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
    m: int,
) -> None:
    """
    Affiche un tableau comparatif de plusieurs affectations.

    Colonnes : stabilité (nombre de paires instables), utilité de Borda moyenne,
    utilité de Borda minimale.

    Paramètres
    ----------
    solutions : dict[str, list[int] ou None]
        Dictionnaire étiquette → vecteur d'affectation.
    CE, CP : list[list[int]]
        Préférences des étudiants et des parcours.
    capacites : list[int]
        Capacités maximales par parcours.
    m : int
        Nombre de parcours (pour les scores de Borda).
    """
    n = len(CE)
    print("\n" + "="*75)
    print("  Q15 — Tableau comparatif des solutions")
    print("="*75)
    entete = (
        f"{'Solution':<22} | {'Stable':^8} | {'Moy Borda':^10}"
        f" | {'Min Borda':^10} | {'Instables':^10}"
    )
    print(entete)
    print("-" * 75)
    for etiquette, aff in solutions.items():
        if aff is None:
            ligne = f"  {etiquette:<20} | {'N/A':^8} | {'N/A':^10} | {'N/A':^10} | {'N/A':^10}"
        else:
            utilites = calculer_utilites_etudiants(aff, CE, m)
            paires = trouver_paires_instables(aff, CE, CP, capacites)
            stable = "OUI" if not paires else f"NON ({len(paires)})"
            ligne = (
                f"  {etiquette:<20} | {stable:^8} | {sum(utilites)/n:^10.2f}"
                f" | {min(utilites):^10} | {len(paires):^10}"
            )
        print(ligne)
    print("=" * 75)
