# Appariement Stable & Programmation Linéaire — Gale-Shapley + PLNE

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Licence : MIT](https://img.shields.io/badge/Licence-MIT-green)

Implémentation et comparaison de plusieurs algorithmes d'affectation étudiant–parcours :
l'algorithme classique de **Gale-Shapley** (dans ses deux orientations) et trois
**formulations PLNE** optimisant l'équité, l'efficacité et une garantie top-*k*.

---

## Problème

On dispose de **n étudiants** et de **m parcours**, chaque parcours ayant une capacité
d'accueil *cap(j)*. Chaque étudiant classe tous les parcours par ordre de préférence
stricte, et chaque parcours classe tous les étudiants de même. Le but est de trouver
une **affectation** (étudiant → parcours) qui respecte les capacités et satisfait un ou
plusieurs critères de justice/efficacité.

Une affectation est **stable** si aucune paire (étudiant, parcours) ne préférerait
mutuellement être appariée plutôt qu'avec leurs affectations courantes — autrement dit,
il n'existe pas de **paire instable** (ou paire bloquante).

Le jeu de données de référence fourni (`data/`) contient 13 étudiants et 10 parcours
(AI2D, BIM, CCA, IMA, MIND, QI, RES, SAR, SESI, STL) pour une capacité totale de 13.

---

## Algorithmes

### Gale-Shapley côté étudiants (`gale_shapley_cote_etudiants`)

Les étudiants font les propositions. Chaque parcours conserve provisoirement ses
meilleurs *cap(j)* candidats vus jusqu'ici, en évincant le moins bien classé dès
qu'un meilleur étudiant se présente. Le processus s'arrête quand aucun étudiant n'est
libre.

**Garantie :** le résultat est l'appariement stable **étudiant-optimal** — chaque
étudiant obtient le meilleur parcours qu'il peut espérer dans *tout* appariement stable.

```
tant qu'il existe un étudiant libre :
    l'étudiant i propose à son prochain vœu j
    si j a une place libre :
        j accepte i
    sinon si i est mieux classé que le moins bon étudiant actuel p de j :
        j évince p (p redevient libre) et accepte i
    sinon :
        j refuse i (i proposera à son vœu suivant)
```

### Gale-Shapley côté parcours (`gale_shapley_cote_parcours`)

Les parcours font les propositions. Chaque étudiant conserve la meilleure offre
reçue jusqu'ici, libérant un parcours si un meilleur lui propose.

**Garantie :** le résultat est l'appariement stable **parcours-optimal** (étudiant-pessimal)
— chaque parcours obtient les meilleurs étudiants possibles parmi tous les appariements
stables, au détriment des étudiants.

---

## Formulations PLNE

Toutes les formulations utilisent des variables binaires **x[i][j] ∈ {0,1}**
où x[i][j] = 1 signifie que l'étudiant *i* est affecté au parcours *j*.

Contraintes communes :
- **(C1)** Chaque étudiant est affecté à exactement un parcours : Σ_j x[i][j] = 1
- **(C2)** Les capacités sont respectées : Σ_i x[i][j] ≤ cap[j]

**Scores de Borda** (utilité) :
- Étudiant *i* dans le parcours *j* : u_etu(i,j) = m − 1 − rang(j dans CE[i])
- Parcours *j* pour l'étudiant *i* : u_parc(j,i) = n − 1 − rang(i dans CP[j])

### Q11 — Équité (`resoudre_equite`)

**Maximise l'utilité minimale des étudiants.**

```
maximiser  z
sous       Σ_j u_etu(i,j)·x[i][j] ≥ z   ∀i     (z ≤ utilité de chaque étudiant)
           (C1), (C2)
```

### Q12 — Efficacité (`resoudre_efficacite`)

**Maximise l'utilité bilatérale totale (étudiants + parcours).**

```
maximiser  Σ_{i,j} [u_etu(i,j) + u_parc(j,i)] · x[i][j]
sous       (C1), (C2)
```

### Q13 — Garantie top-k (`resoudre_top_k`)

**Maximise l'utilité bilatérale avec une contrainte de top-k :**
chaque étudiant doit obtenir l'un de ses *k* meilleurs vœux.

```
maximiser  Σ_{i,j} [u_etu(i,j) + u_parc(j,i)] · x[i][j]
sous       Σ_j u_etu(i,j)·x[i][j] ≥ m − k   ∀i     (équivalent à top-k)
           (C1), (C2)
```

### Q14 — k minimal (`trouver_k_minimal`)

Recherche linéaire sur k = 1, 2, … jusqu'à ce que Q13 admette un **mariage parfait**
(chaque étudiant affecté à l'un de ses *k* premiers vœux).
Sur le jeu de données de référence : **k_min = 5**.

---

## Résultats

Tous les résultats sont obtenus sur le jeu de données de référence (13 étudiants, 10 parcours).

### Tableau comparatif

| Solution            | Stable      | Moy. Borda | Min. Borda | Paires instables |
|---------------------|-------------|------------|------------|------------------|
| GS côté étudiants   | **OUI**     | 7,85       | 4          | **0**            |
| GS côté parcours    | **OUI**     | 7,85       | 4          | **0**            |
| Q11 équité          | NON         | **8,08**   | **5**      | 6                |
| Q12 efficacité      | NON         | 8,00       | 4          | 4                |
| Q14 k=5             | NON         | 7,85       | **5**      | 4                |

**Observations principales :**

- Sur ce jeu de données, les deux variantes de GS produisent le **même** appariement
  stable unique.
- La formulation PLNE d'équité (Q11) améliore l'utilité minimale de +1 point de Borda
  par rapport à GS, au prix de la stabilité.
- Aucun algorithme n'atteint simultanément la stabilité *et* une utilité minimale
  supérieure à celle de GS, confirmant le compromis fondamental de la théorie des
  appariements stables.

### Performances

Instances aléatoires, m = 9 parcours, moyenne sur 10 essais :

| n      | GS côté étudiants (ms) | GS côté parcours (ms) | Itér. étudiants | Itér. parcours |
|--------|------------------------|-----------------------|-----------------|----------------|
| 200    | 0,18                   | 0,29                  | 256             | 835            |
| 600    | 0,50                   | 0,99                  | 699             | 2 906          |
| 1 000  | 0,88                   | 1,78                  | 1 146           | 5 228          |
| 1 400  | 1,37                   | 2,58                  | 1 544           | 7 316          |
| 2 000  | 1,89                   | 3,82                  | 2 154           | 10 878         |

Les deux variantes ont une croissance **linéaire** en n (m fixé), ce qui confirme
la borne O(n·m). À n = 2 000, le côté étudiants utilise ~12 % du budget n·m ;
le côté parcours ~60 %.

---

## Analyse de la complexité

| Composant                   | Complexité temporelle  | Remarques                                          |
|-----------------------------|------------------------|----------------------------------------------------|
| GS côté étudiants           | O(n·m·log cap)         | opérations sur tas à chaque éviction               |
| GS côté parcours            | O(n·m)                 | consultations O(1) grâce aux rangs précalculés     |
| Précalcul des rangs         | O(n·m)                 | amorti sur toutes les comparaisons                 |
| Vérification de stabilité   | O(n·m)                 | table de rangs + un passage sur toutes les paires  |
| PLNE (Q11/Q12/Q13)          | NP-difficile (PLNE binaire) | tractable pour n ≤ ~50, m ≤ 10 avec CBC       |
| Recherche k minimal (Q14)   | O(m) × PLNE            | parcours linéaire sur k = 1…m                      |

---

## Lancer le projet

### Installation

```bash
git clone <url-du-dépôt>
cd <dépôt>
pip install -r requirements.txt
```

### Exécution complète

```bash
python3 main.py
```

Lance les deux variantes de GS sur le jeu de données réel, mesure les performances
sur des instances aléatoires jusqu'à n = 2 000, résout toutes les formulations PLNE
et affiche le tableau comparatif. Les courbes de performances sont sauvegardées dans
`courbes_performances.png`.

### Tests uniquement

```bash
pytest tests/ -v
```

30 tests répartis en `test_gale_shapley.py` (16) et `test_plne.py` (14) :
cas trivial, sans conflit, avec éviction, propriétés d'optimalité,
vérification de stabilité sur 50 instances aléatoires, équité/efficacité/top-k/k-minimal.

---

## Structure du projet

```
.
├── src/
│   ├── utils.py           # lecture des fichiers, tables de rangs, Borda, stabilité, affichage
│   ├── gale_shapley.py    # GS côté étudiants et côté parcours + mesure des performances
│   └── plne.py            # formulations PLNE Q11–Q14, tableau comparatif Q15
├── tests/
│   ├── test_gale_shapley.py
│   └── test_plne.py
├── data/
│   ├── PrefEtu.txt        # préférences des étudiants (13 étudiants × 10 parcours)
│   └── PrefSpe.txt        # préférences des parcours + capacités
├── main.py                # point d'entrée
├── requirements.txt
└── .gitignore
```

---

## Dépendances

```
pulp>=2.7
numpy>=1.24
matplotlib>=3.7
pytest>=7.4
```

Gurobi est utilisé automatiquement s'il est disponible (bien plus rapide pour les
grandes instances PLNE) ; le code se replie sur PuLP/CBC de façon transparente.

---

## Licence

MIT
