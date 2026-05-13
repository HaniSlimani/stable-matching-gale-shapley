"""Algorithmes de Gale-Shapley pour l'appariement stable et mesure des performances."""

from __future__ import annotations

import collections
import heapq
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import construire_rangs_parcours, construire_rangs_etudiants


# ---------------------------------------------------------------------------
# Algorithmes de Gale-Shapley
# ---------------------------------------------------------------------------

def gale_shapley_cote_etudiants(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
) -> tuple[list[int], int]:
    """
    Gale-Shapley côté étudiants : produit l'appariement stable étudiant-optimal.

    Chaque étudiant obtient le meilleur parcours qu'il peut obtenir dans
    *tout* appariement stable. Les étudiants font les propositions ; chaque
    parcours conserve provisoirement ses ``capacite`` meilleurs candidats vus
    jusqu'ici, en évincant le moins bien classé dès qu'un meilleur arrive.

    Algorithme
    ----------
    Tant qu'il existe un étudiant libre :
        - l'étudiant i propose à son prochain parcours préféré j ;
        - si j a une place libre → acceptation directe ;
        - si i est mieux classé que le moins bon étudiant actuel de j → éviction + acceptation ;
        - sinon j refuse i, qui proposera au suivant dans sa liste.

    Paramètres
    ----------
    CE : list[list[int]]
        CE[i] = parcours ordonnés par préférence pour l'étudiant i (meilleur en premier).
    CP : list[list[int]]
        CP[j] = étudiants ordonnés par préférence pour le parcours j (meilleur en premier).
    capacites : list[int]
        capacites[j] = nombre maximum d'étudiants acceptés par le parcours j.

    Retour
    ------
    affectation : list[int]
        affectation[i] = indice du parcours de l'étudiant i, ou -1 si non affecté.
    nb_iterations : int
        Nombre total de tours de boucle effectués.

    Complexité
    ----------
    O(n × m) propositions au pire ; chaque tour coûte O(log cap_j) pour le tas.
    Total : O(n × m × log(cap_max)).
    """
    n, m = len(CE), len(CP)
    rangs_p = construire_rangs_parcours(CP, n)

    # next_prop[i] = indice du prochain parcours à qui l'étudiant i doit proposer
    next_prop = [0] * n
    libres = collections.deque(range(n))
    affectation = [-1] * n

    # tas max par parcours : (-rang, etudiant) → le sommet est le moins préféré
    tas: list[list] = [[] for _ in range(m)]
    taille = [0] * m
    nb_iter = 0

    while libres:
        i = libres[0]
        nb_iter += 1
        if next_prop[i] >= m:
            libres.popleft()  # a proposé à tous les parcours, reste non affecté
            continue

        j = CE[i][next_prop[i]]
        next_prop[i] += 1
        r = rangs_p[j][i]

        if taille[j] < capacites[j]:
            # place disponible : acceptation directe
            affectation[i] = j
            heapq.heappush(tas[j], (-r, i))
            taille[j] += 1
            libres.popleft()
        elif capacites[j] > 0:
            # parcours plein (capacité > 0) : comparaison avec le moins bon étudiant actuel
            pire_neg, pire_etu = tas[j][0]
            if r < -pire_neg:
                # i est mieux classé que le moins bon : éviction et remplacement
                heapq.heapreplace(tas[j], (-r, i))
                affectation[i] = j
                affectation[pire_etu] = -1
                libres.popleft()
                libres.append(pire_etu)
            # sinon : le parcours préfère sa liste actuelle, i doit réessayer ailleurs

    return affectation, nb_iter


def gale_shapley_cote_parcours(
    CE: list[list[int]],
    CP: list[list[int]],
    capacites: list[int],
) -> tuple[list[int], int]:
    """
    Gale-Shapley côté parcours : produit l'appariement stable parcours-optimal.

    Chaque parcours obtient les meilleurs étudiants possibles parmi tous les
    appariements stables, au détriment des étudiants (résultat étudiant-pessimal).
    Les parcours font les propositions ; chaque étudiant conserve la meilleure
    offre reçue et la libère si une offre préférable arrive.

    Paramètres
    ----------
    CE : list[list[int]]
        Préférences des étudiants.
    CP : list[list[int]]
        Préférences des parcours.
    capacites : list[int]
        Capacités maximales par parcours.

    Retour
    ------
    affectation : list[int]
        affectation[i] = indice du parcours de l'étudiant i, ou -1 si non affecté.
    nb_iterations : int
        Nombre total de tours de boucle effectués.

    Complexité
    ----------
    O(n × m) propositions au pire ; chaque tour coûte O(1) grâce aux rangs précalculés.
    Total : O(n × m).
    """
    n, m = len(CE), len(CP)
    rangs_e = construire_rangs_etudiants(CE, m)

    next_prop = [0] * m
    affectation = [-1] * n
    meilleur_rang = [None] * n  # rang du meilleur parcours actuellement détenu par chaque étudiant
    taille = [0] * m
    actifs = collections.deque(range(m))
    nb_iter = 0

    while actifs:
        j = actifs[0]
        nb_iter += 1
        if next_prop[j] >= n:
            actifs.popleft()
            continue

        i = CP[j][next_prop[j]]
        next_prop[j] += 1
        r = rangs_e[i][j]

        if affectation[i] == -1:
            # étudiant libre : acceptation
            affectation[i] = j
            meilleur_rang[i] = r
            taille[j] += 1
            if taille[j] >= capacites[j]:
                actifs.popleft()
        else:
            # étudiant déjà affecté : comparaison avec l'offre actuelle
            if r < meilleur_rang[i]:
                ancien = affectation[i]
                affectation[i] = j
                meilleur_rang[i] = r
                taille[ancien] -= 1
                taille[j] += 1
                # l'ancien parcours a perdu une place : il redevient actif si besoin
                if taille[ancien] == capacites[ancien] - 1:
                    actifs.append(ancien)
                if taille[j] >= capacites[j]:
                    actifs.popleft()
            # sinon : l'étudiant préfère son affectation actuelle, il refuse j

    return affectation, nb_iter


# ---------------------------------------------------------------------------
# Générateurs d'instances aléatoires
# ---------------------------------------------------------------------------

def generer_preferences_etudiants(n: int, m: int) -> list[list[int]]:
    """
    Génère des listes de préférences aléatoires uniformes pour n étudiants sur m parcours.

    Paramètres
    ----------
    n : int
        Nombre d'étudiants.
    m : int
        Nombre de parcours.

    Retour
    ------
    list[list[int]]
        CE[i] = permutation aléatoire uniforme de {0, …, m−1}.

    Complexité
    ----------
    O(n × m).
    """
    base = list(range(m))
    CE = []
    for _ in range(n):
        pref = base[:]
        random.shuffle(pref)
        CE.append(pref)
    return CE


def generer_preferences_parcours(n: int, m: int) -> list[list[int]]:
    """
    Génère des listes de préférences aléatoires uniformes pour m parcours sur n étudiants.

    Paramètres
    ----------
    n : int
        Nombre d'étudiants.
    m : int
        Nombre de parcours.

    Retour
    ------
    list[list[int]]
        CP[j] = permutation aléatoire uniforme de {0, …, n−1}.

    Complexité
    ----------
    O(n × m).
    """
    base = list(range(n))
    CP = []
    for _ in range(m):
        pref = base[:]
        random.shuffle(pref)
        CP.append(pref)
    return CP


def generer_capacites_equilibrees(n: int, m: int) -> list[int]:
    """
    Génère des capacités équilibrées pour m parcours dont la somme vaut n.

    Paramètres
    ----------
    n : int
        Nombre total d'étudiants (= capacité totale).
    m : int
        Nombre de parcours.

    Retour
    ------
    list[int]
        capacites[j] = ⌊n/m⌋ ou ⌈n/m⌉ de façon à ce que la somme vaille n.

    Complexité
    ----------
    O(m).
    """
    base, reste = divmod(n, m)
    capacites = [base] * m
    for j in range(reste):
        capacites[j] += 1
    return capacites


# ---------------------------------------------------------------------------
# Mesure des performances
# ---------------------------------------------------------------------------

def mesurer_performances(
    algo,
    valeurs_n: list[int],
    m: int = 9,
    nb_essais: int = 10,
) -> tuple[list[float], list[float]]:
    """
    Mesure les performances d'une variante de GS sur plusieurs tailles d'instance.

    Paramètres
    ----------
    algo : callable
        Fonction de signature ``(CE, CP, capacites) → (affectation, nb_iter)``.
    valeurs_n : list[int]
        Valeurs de n (nombre d'étudiants) à tester.
    m : int
        Nombre de parcours (fixé pour tous les essais).
    nb_essais : int
        Nombre d'essais aléatoires moyennés par valeur de n.

    Retour
    ------
    temps_moyens : list[float]
        Temps de calcul moyen (en secondes) par valeur de n.
    iterations_moyennes : list[float]
        Nombre moyen de tours de boucle par valeur de n.

    Complexité
    ----------
    O(|valeurs_n| × nb_essais × n × m) au total.
    """
    temps_moyens, iterations_moyennes = [], []
    for n in valeurs_n:
        caps = generer_capacites_equilibrees(n, m)
        temps, iterations = [], []
        for _ in range(nb_essais):
            CE = generer_preferences_etudiants(n, m)
            CP = generer_preferences_parcours(n, m)
            t0 = time.time()
            _, nb_it = algo(CE, CP, caps)
            temps.append(time.time() - t0)
            iterations.append(nb_it)
        temps_moyens.append(sum(temps) / nb_essais)
        iterations_moyennes.append(sum(iterations) / nb_essais)
        print(
            f"  n={n:5d} | temps moy={temps_moyens[-1]*1000:.2f} ms"
            f" | itér moy={iterations_moyennes[-1]:.0f}"
        )
    return temps_moyens, iterations_moyennes


def tracer_courbes(
    valeurs_n: list[int],
    temps_etu: list[float],
    temps_parc: list[float],
    iters_etu: list[float],
    iters_parc: list[float],
    chemin_sortie: str,
    m: int = 9,
) -> None:
    """
    Sauvegarde un graphique comparatif des performances des deux variantes de GS.

    Panneau gauche  : temps de calcul moyen (ms) en fonction de n.
    Panneau droit   : nombre moyen d'itérations en fonction de n,
                      avec la borne théorique n×m en pointillé.

    Paramètres
    ----------
    valeurs_n : list[int]
        Valeurs de n utilisées lors des mesures.
    temps_etu, temps_parc : list[float]
        Temps moyens (en secondes) pour GS côté étudiants et côté parcours.
    iters_etu, iters_parc : list[float]
        Nombres moyens d'itérations pour les deux variantes.
    chemin_sortie : str
        Chemin du fichier image à sauvegarder.
    m : int
        Nombre de parcours (pour la droite de référence n×m).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(valeurs_n, [t * 1000 for t in temps_etu], "b-o", label="Côté étudiants", lw=2)
    ax1.plot(valeurs_n, [t * 1000 for t in temps_parc], "r-s", label="Côté parcours", lw=2)
    ax1.set_xlabel("Nombre d'étudiants n")
    ax1.set_ylabel("Temps de calcul moyen (ms)")
    ax1.set_title("Évolution du temps de calcul")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(valeurs_n, iters_etu, "b-o", label="Côté étudiants", lw=2)
    ax2.plot(valeurs_n, iters_parc, "r-s", label="Côté parcours", lw=2)
    ax2.plot(valeurs_n, [n * m for n in valeurs_n], "g--", label="n×m (borne théorique)", lw=1.5)
    ax2.set_xlabel("Nombre d'étudiants n")
    ax2.set_ylabel("Nombre moyen d'itérations")
    ax2.set_title("Évolution du nombre d'itérations")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(chemin_sortie, dpi=150, bbox_inches="tight")
    print(f"  Courbes sauvegardées : {chemin_sortie}")
