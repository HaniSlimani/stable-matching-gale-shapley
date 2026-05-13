"""Suite de tests pytest pour les formulations PLNE (Q11–Q14)."""

import pytest

from src.plne import resoudre_equite, resoudre_efficacite, resoudre_top_k, trouver_k_minimal
from src.utils import calculer_utilites_etudiants, trouver_paires_instables


# ---------------------------------------------------------------------------
# Instance de référence partagée
# ---------------------------------------------------------------------------
#
# 4 étudiants, 2 parcours, capacités [2, 2].
#
# CE :
#   Étudiant 0 : [0, 1]
#   Étudiant 1 : [0, 1]
#   Étudiant 2 : [1, 0]
#   Étudiant 3 : [1, 0]
#
# CP :
#   Parcours 0 : [0, 1, 2, 3]   (préfère l'étudiant 0)
#   Parcours 1 : [2, 3, 0, 1]   (préfère l'étudiant 2)
#
# Unique appariement stable : {0→0, 1→0, 2→1, 3→1}
# Tout le monde obtient son premier vœu → Borda = m−1 = 1 pour tous.

CE_REF = [[0, 1], [0, 1], [1, 0], [1, 0]]
CP_REF = [[0, 1, 2, 3], [2, 3, 0, 1]]
CAPS_REF = [2, 2]
NOMS_ETU = ["E0", "E1", "E2", "E3"]
NOMS_PARC = ["P0", "P1"]
M_REF = 2


# ---------------------------------------------------------------------------
# Q11 — Équité
# ---------------------------------------------------------------------------

class TestEquite:
    def test_retourne_une_affectation(self):
        """La résolution doit retourner une affectation non nulle."""
        aff = resoudre_equite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        assert aff is not None
        assert len(aff) == len(CE_REF)

    def test_tous_les_etudiants_affectes(self):
        """Tous les étudiants doivent être affectés (aucun −1)."""
        aff = resoudre_equite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        assert all(j != -1 for j in aff)

    def test_utilite_minimale_maximisee(self):
        """Chacun obtient son premier vœu → utilité minimale = m−1 = 1."""
        aff = resoudre_equite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        utilites = calculer_utilites_etudiants(aff, CE_REF, M_REF)
        assert min(utilites) == M_REF - 1

    def test_capacites_respectees(self):
        """Le nombre d'étudiants affectés à chaque parcours ne doit pas dépasser sa capacité."""
        from collections import Counter
        aff = resoudre_equite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        compte = Counter(j for j in aff if j != -1)
        for j, cap in enumerate(CAPS_REF):
            assert compte.get(j, 0) <= cap


# ---------------------------------------------------------------------------
# Q12 — Efficacité
# ---------------------------------------------------------------------------

class TestEfficacite:
    def test_retourne_une_affectation(self):
        """La résolution doit retourner une affectation non nulle."""
        aff = resoudre_efficacite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        assert aff is not None

    def test_tous_les_etudiants_affectes(self):
        """Tous les étudiants doivent être affectés."""
        aff = resoudre_efficacite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        assert all(j != -1 for j in aff)

    def test_utilite_totale_maximale(self):
        """L'utilité totale optimale doit valoir n × (m−1) (tous au premier vœu)."""
        aff = resoudre_efficacite(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC, verbose=False)
        utilites = calculer_utilites_etudiants(aff, CE_REF, M_REF)
        n = len(CE_REF)
        assert sum(utilites) == n * (M_REF - 1)


# ---------------------------------------------------------------------------
# Q13 — Contrainte top-k
# ---------------------------------------------------------------------------

class TestTopK:
    def test_k_egal_m_toujours_faisable(self):
        """k = m n'impose aucune contrainte réelle ; une solution doit exister."""
        aff = resoudre_top_k(
            CE_REF, CP_REF, CAPS_REF, M_REF,
            NOMS_ETU, NOMS_PARC, verbose=False,
        )
        assert aff is not None

    def test_k1_faisable_quand_possible(self):
        """Sur l'instance de référence, tout le monde peut obtenir son premier vœu → k=1 faisable."""
        aff = resoudre_top_k(
            CE_REF, CP_REF, CAPS_REF, 1,
            NOMS_ETU, NOMS_PARC, verbose=False,
        )
        assert aff is not None
        utilites = calculer_utilites_etudiants(aff, CE_REF, M_REF)
        assert all(u == M_REF - 1 for u in utilites)

    def test_k1_infaisable_quand_impossible(self):
        """
        Instance tendue : 3 étudiants, 3 parcours (cap 1 chacun).
        Les étudiants 0 et 1 veulent tous les deux le parcours 0 en premier vœu
        → k=1 est infaisable (un seul peut l'obtenir).
        """
        CE = [[0, 1, 2], [0, 1, 2], [2, 1, 0]]
        CP = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
        caps = [1, 1, 1]
        aff = resoudre_top_k(CE, CP, caps, 1, ["E0", "E1", "E2"], ["P0", "P1", "P2"], verbose=False)
        assert aff is None

    def test_capacites_respectees(self):
        """Les capacités doivent être respectées dans la solution top-k."""
        from collections import Counter
        aff = resoudre_top_k(
            CE_REF, CP_REF, CAPS_REF, 2,
            NOMS_ETU, NOMS_PARC, verbose=False,
        )
        if aff is not None:
            compte = Counter(j for j in aff if j != -1)
            for j, cap in enumerate(CAPS_REF):
                assert compte.get(j, 0) <= cap


# ---------------------------------------------------------------------------
# Q14 — k minimal
# ---------------------------------------------------------------------------

class TestKMinimal:
    def test_k_min_egal_1_quand_premiers_voeux_compatibles(self):
        """Sur l'instance de référence, tous obtiennent leur premier vœu → k_min = 1."""
        k, aff = trouver_k_minimal(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC)
        assert k == 1
        assert aff is not None

    def test_mariage_parfait(self):
        """L'affectation retournée par Q14 doit être un mariage parfait (aucun non affecté)."""
        _, aff = trouver_k_minimal(CE_REF, CP_REF, CAPS_REF, NOMS_ETU, NOMS_PARC)
        assert all(j != -1 for j in aff)

    def test_k_min_superieur_a_1_en_cas_de_conflit(self):
        """
        Instance avec conflit : les étudiants 0 et 1 veulent tous les deux le parcours 0
        → k=1 impossible ; k_min doit être ≥ 2.
        """
        CE = [[0, 1, 2], [0, 1, 2], [2, 0, 1]]
        CP = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
        caps = [1, 1, 1]
        k, aff = trouver_k_minimal(CE, CP, caps, ["E0", "E1", "E2"], ["P0", "P1", "P2"])
        assert k is not None and k >= 2
        assert aff is not None and all(j != -1 for j in aff)
