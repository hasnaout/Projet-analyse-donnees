# Projet d'analyse de données : quels facteurs influencent la note en statistique ?

Projet Python du module *Analyse de Données et classification*.

## Objectif

Analyser un échantillon simulé de 300 étudiants (Biologie, Chimie, Informatique) avec trois méthodes du cours :

1. **Régression linéaire** : `note_stat` expliquée par `heures_etude` (+ bonus : régression multiple avec `moyenne_bac`)
2. **ANOVA à un facteur** : `note_stat` selon `filiere`, comparaisons par paires de Tukey (+ bonus : Kruskal-Wallis)
3. **Khi-2 d'indépendance** : (`logement`, `assiduite`) et (`sexe`, `filiere`)

Les données sont simulées pour l'exercice et ne décrivent aucun étudiant réel.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `projet_etudiant.py` | script complet, organisé en parties 0 à 4 (nettoyage, descriptif, régression, ANOVA, khi-2) |
| `donnees_projet.csv` | données (300 lignes, 10 colonnes) |
| `Rapport_projet_analyse_donnees.pdf` | rapport du projet |

## Exécution

Python 3.9 ou plus est requis (scipy ≥ 1.8 pour `tukey_hsd`).

```bash
pip install pandas numpy "scipy>=1.8" matplotlib seaborn
python projet_etudiant.py
```

Le script doit être lancé depuis le dossier qui contient `donnees_projet.csv`. Les résultats s'affichent dans la console et les graphiques s'ouvrent les uns après les autres (fermer chaque fenêtre pour passer au graphique suivant).
