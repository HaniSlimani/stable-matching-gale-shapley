"""Suite de tests pytest pour les algorithmes de Gale-Shapley."""

import pytest

from src.gale_shapley import (
    gale_shapley_cote_etudiants,
    gale_shapley_cote_parcours,
    generer_preferences_etudiants,
    generer_preferences_parcours,
    generer_capacites_equilibrees,
)
from src.utils import trouver_paires_instables, calculer_utilites_etudiants


# ---------------------------------------------------------------------------
# Auxiliaire
# ---------------------------------------------------------------------------

def _est_stable(affectation, CE, CP, capacites):
    """Retourne True si l'affectation ne contient aucune paire instable."""
    return len(trouver_paires_instables(affectation, CE, CP, capacites)) == 0


# ---------------------------------------------------------------------------
# Cas trivial : 1 étudiant, 1 parcours
# ---------------------------------------------------------------------------

class TestCasTrivial:
    CE = [[0]]
    CP = [[0]]
    caps = [1]

    def test_cote_etudiants_affecte(self):
        """L'étudiant unique doit être affecté au seul parcours."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert aff == [0]

    def test_cote_parcours_affecte(self):
        """L'étudiant unique doit être affecté au seul parcours (côté parcours)."""
        aff, _ = gale_shapley_cote_parcours(self.CE, self.CP, self.caps)
        assert aff == [0]

    def test_stabilite(self):
        """L'affectation triviale doit être stable."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert _est_stable(aff, self.CE, self.CP, self.caps)


# ---------------------------------------------------------------------------
# Sans conflit : chaque étudiant préfère un parcours différent en premier vœu
# ---------------------------------------------------------------------------

class TestSansConflit:
    """
    3 étudiants, 3 parcours, capacité 1 chacun.
    Étudiant 0 → parcours 0, étudiant 1 → parcours 1, étudiant 2 → parcours 2.
    Tout le monde doit obtenir son premier vœu dans les deux variantes de GS.
    """
    CE = [[0, 1, 2], [1, 0, 2], [2, 0, 1]]
    CP = [[0, 1, 2], [1, 0, 2], [2, 0, 1]]
    caps = [1, 1, 1]

    def test_cote_etudiants_premiers_voeux(self):
        """Chaque étudiant doit obtenir son premier vœu (côté étudiants)."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert aff[0] == 0
        assert aff[1] == 1
        assert aff[2] == 2

    def test_cote_parcours_premiers_voeux(self):
        """Chaque étudiant doit obtenir son premier vœu (côté parcours)."""
        aff, _ = gale_shapley_cote_parcours(self.CE, self.CP, self.caps)
        assert aff[0] == 0
        assert aff[1] == 1
        assert aff[2] == 2

    def test_utilite_maximale(self):
        """Sans conflit, chaque étudiant doit avoir le score de Borda maximal."""
        m = len(self.CP)
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        utilites = calculer_utilites_etudiants(aff, self.CE, m)
        assert all(u == m - 1 for u in utilites)

    def test_stabilite(self):
        """L'affectation sans conflit doit être stable."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert _est_stable(aff, self.CE, self.CP, self.caps)


# ---------------------------------------------------------------------------
# Avec conflit et éviction
# ---------------------------------------------------------------------------

class TestAvecConflit:
    """
    2 étudiants placent tous les deux le parcours 0 en premier vœu.
    Le parcours 0 a une capacité de 1 et préfère l'étudiant 0.

    Déroulement attendu (côté étudiants) :
        - Étudiant 0 propose au parcours 0 → accepté.
        - Étudiant 1 propose au parcours 0 → refusé (0 est mieux classé).
        - Étudiant 1 propose au parcours 1 → accepté.
    """
    CE = [[0, 1], [0, 1]]   # les deux préfèrent le parcours 0
    CP = [[0, 1], [0, 1]]   # parcours 0 préfère étudiant 0 ; parcours 1 préfère étudiant 0
    caps = [1, 1]

    def test_tous_affectes(self):
        """Tous les étudiants doivent être affectés malgré le conflit."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert all(j != -1 for j in aff)

    def test_etudiant0_premier_voeu(self):
        """L'étudiant 0, préféré du parcours 0, doit l'obtenir."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert aff[0] == 0

    def test_etudiant1_deuxieme_voeu(self):
        """L'étudiant 1, évincé du parcours 0, doit obtenir le parcours 1."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert aff[1] == 1

    def test_stabilite_apres_conflit(self):
        """L'affectation résultant d'un conflit doit rester stable."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert _est_stable(aff, self.CE, self.CP, self.caps)


# ---------------------------------------------------------------------------
# Propriétés d'optimalité
# ---------------------------------------------------------------------------

class TestOptimalite:
    """
    Instance classique à 3 étudiants et 3 parcours (ordre total des deux côtés).

    Avec un ordre total strict des deux côtés, il n'existe qu'un seul
    appariement stable ; les deux variantes de GS doivent le produire.
    La propriété clé testée est que GS côté étudiants donne une utilité
    totale ≥ à celle de GS côté parcours.
    """
    CE = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    CP = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
    caps = [1, 1, 1]

    def test_cote_etudiants_stable(self):
        """GS côté étudiants doit produire un appariement stable."""
        aff, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        assert _est_stable(aff, self.CE, self.CP, self.caps)

    def test_cote_parcours_stable(self):
        """GS côté parcours doit produire un appariement stable."""
        aff, _ = gale_shapley_cote_parcours(self.CE, self.CP, self.caps)
        assert _est_stable(aff, self.CE, self.CP, self.caps)

    def test_etudiant_optimal_meilleure_utilite(self):
        """GS côté étudiants doit donner une utilité totale ≥ à celle de GS côté parcours."""
        m = len(self.CP)
        aff_etu, _ = gale_shapley_cote_etudiants(self.CE, self.CP, self.caps)
        aff_parc, _ = gale_shapley_cote_parcours(self.CE, self.CP, self.caps)
        utilites_etu = calculer_utilites_etudiants(aff_etu, self.CE, m)
        utilites_parc = calculer_utilites_etudiants(aff_parc, self.CE, m)
        assert sum(utilites_etu) >= sum(utilites_parc)


# ---------------------------------------------------------------------------
# Stabilité sur des instances aléatoires (50 tirages)
# ---------------------------------------------------------------------------

class TestStabiliteAleatoire:
    def test_cote_etudiants_toujours_stable(self):
        """GS côté étudiants doit produire un appariement stable sur 50 instances aléatoires."""
        import random
        random.seed(42)
        for _ in range(50):
            n, m = random.randint(5, 20), random.randint(3, 8)
            CE = generer_preferences_etudiants(n, m)
            CP = generer_preferences_parcours(n, m)
            caps = generer_capacites_equilibrees(n, m)
            aff, _ = gale_shapley_cote_etudiants(CE, CP, caps)
            assert _est_stable(aff, CE, CP, caps), (
                "GS côté étudiants doit produire un appariement stable"
            )

    def test_cote_parcours_toujours_stable(self):
        """GS côté parcours doit produire un appariement stable sur 50 instances aléatoires."""
        import random
        random.seed(99)
        for _ in range(50):
            n, m = random.randint(5, 20), random.randint(3, 8)
            CE = generer_preferences_etudiants(n, m)
            CP = generer_preferences_parcours(n, m)
            caps = generer_capacites_equilibrees(n, m)
            aff, _ = gale_shapley_cote_parcours(CE, CP, caps)
            assert _est_stable(aff, CE, CP, caps), (
                "GS côté parcours doit produire un appariement stable"
            )
