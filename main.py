"""Point d'entrée : exécute Gale-Shapley et les formulations PLNE sur le jeu de données réel."""

from __future__ import annotations

import pathlib
import sys

DOSSIER_DONNEES = pathlib.Path(__file__).parent / "data"

from src.utils import (
    lire_preferences_etudiants,
    lire_preferences_parcours,
    afficher_affectation,
    calculer_utilites_etudiants,
    trouver_paires_instables,
)
from src.gale_shapley import (
    gale_shapley_cote_etudiants,
    gale_shapley_cote_parcours,
    mesurer_performances,
    tracer_courbes,
)
from src.plne import (
    resoudre_equite,
    resoudre_efficacite,
    resoudre_top_k,
    trouver_k_minimal,
    afficher_tableau_comparatif,
)


def main() -> None:
    # -----------------------------------------------------------------------
    # Chargement des données
    # -----------------------------------------------------------------------
    try:
        CE, noms_etudiants = lire_preferences_etudiants(DOSSIER_DONNEES / "PrefEtu.txt")
        CP, capacites, noms_parcours = lire_preferences_parcours(DOSSIER_DONNEES / "PrefSpe.txt")
    except FileNotFoundError as exc:
        sys.exit(f"Fichier de données introuvable : {exc}")

    n, m = len(CE), len(CP)
    print(f"\n{'='*60}")
    print("  Appariement Stable & Programmation Linéaire")
    print(f"{'='*60}")
    print(f"  {n} étudiants, {m} parcours")
    print(f"  Capacités : {dict(zip(noms_parcours, capacites))}")

    # -----------------------------------------------------------------------
    # Partie 1 — Gale-Shapley
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  PARTIE 1 — Gale-Shapley")
    print("="*60)

    print("\n--- GS côté étudiants ---")
    aff_etu, iter_etu = gale_shapley_cote_etudiants(CE, CP, capacites)
    afficher_affectation(aff_etu, noms_etudiants, noms_parcours, "GS Côté étudiants (étudiant-optimal)")
    print(f"  Nombre d'itérations : {iter_etu}")
    utilites_etu = calculer_utilites_etudiants(aff_etu, CE, m)
    print(f"  Utilité totale  : {sum(utilites_etu)}")
    print(f"  Utilité moyenne : {sum(utilites_etu)/n:.2f}")
    print(f"  Utilité minimale: {min(utilites_etu)}")
    print(f"  Paires instables: {len(trouver_paires_instables(aff_etu, CE, CP, capacites))}")

    print("\n--- GS côté parcours ---")
    aff_parc, iter_parc = gale_shapley_cote_parcours(CE, CP, capacites)
    afficher_affectation(aff_parc, noms_etudiants, noms_parcours, "GS Côté parcours (parcours-optimal)")
    print(f"  Nombre d'itérations : {iter_parc}")
    utilites_parc = calculer_utilites_etudiants(aff_parc, CE, m)
    print(f"  Utilité totale  : {sum(utilites_parc)}")
    print(f"  Utilité moyenne : {sum(utilites_parc)/n:.2f}")
    print(f"  Utilité minimale: {min(utilites_parc)}")
    print(f"  Paires instables: {len(trouver_paires_instables(aff_parc, CE, CP, capacites))}")

    print(f"\n  Même affectation ? {'OUI' if aff_etu == aff_parc else 'NON'}")

    # -----------------------------------------------------------------------
    # Partie 1 — Mesure des performances sur des instances aléatoires
    # -----------------------------------------------------------------------
    print("\n--- Mesure des performances (m=9 parcours, 10 essais par n) ---")
    valeurs_n = list(range(200, 2001, 200))

    print("\n  GS côté étudiants :")
    temps_etu, iters_etu = mesurer_performances(gale_shapley_cote_etudiants, valeurs_n, m=9, nb_essais=10)

    print("\n  GS côté parcours :")
    temps_parc, iters_parc = mesurer_performances(gale_shapley_cote_parcours, valeurs_n, m=9, nb_essais=10)

    chemin_fig = pathlib.Path(__file__).parent / "courbes_performances.png"
    tracer_courbes(valeurs_n, temps_etu, temps_parc, iters_etu, iters_parc, str(chemin_fig))

    print("\n  Analyse de la complexité (n=2000, m=9) :")
    print(f"    Ratio itérations/(n×m) côté étudiants : {iters_etu[-1]/(2000*9):.3f}")
    print(f"    Ratio itérations/(n×m) côté parcours  : {iters_parc[-1]/(2000*9):.3f}")

    # -----------------------------------------------------------------------
    # Partie 2 — Formulations PLNE
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("  PARTIE 2 — Formulations PLNE")
    print("="*60)

    aff_q11 = resoudre_equite(CE, CP, capacites, noms_etudiants, noms_parcours)
    aff_q12 = resoudre_efficacite(CE, CP, capacites, noms_etudiants, noms_parcours)

    print("\n" + "="*60)
    print("  Q13 — Top-k (exemple k=3)")
    print("="*60)
    aff_q13 = resoudre_top_k(CE, CP, capacites, 3, noms_etudiants, noms_parcours)

    k_min, aff_q14 = trouver_k_minimal(CE, CP, capacites, noms_etudiants, noms_parcours)

    # -----------------------------------------------------------------------
    # Tableau comparatif (Q15)
    # -----------------------------------------------------------------------
    solutions = {
        "GS côté étudiants": aff_etu,
        "GS côté parcours":  aff_parc,
        "Q11 équité":        aff_q11,
        "Q12 efficacité":    aff_q12,
        f"Q14 k={k_min}":    aff_q14,
    }
    afficher_tableau_comparatif(solutions, CE, CP, capacites, m)

    print("\nTerminé.")


if __name__ == "__main__":
    main()
