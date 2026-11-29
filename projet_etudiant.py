# %% [markdown]
# # PROJET : Analyse de données · régression linéaire, ANOVA, khi-2
# Nom, prénom : Outaleb Hasna   Groupe : 2
# Bibliothèques : pandas, numpy, scipy, matplotlib, seaborn (statsmodels autorisé en option).
# Complétez les zones "# TODO". Commentez vos choix et interprétez TOUS vos résultats par écrit.
# %%
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
sns.set_theme(style="whitegrid")
ALPHA = 0.05
NOMS_FILIERE=["Biologie","Chimie","Informatique"]

# %% PARTIE 0 : chargement et nettoyage (2 pts)
df=pd.read_csv("donnees_projet.csv")
# TODO 0.1 : dimensions, types, valeurs manquantes par variable
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
# on a 300 étudiants, 10 variables : 4 quantitatives, 5 qualitatives, 1 identifiant.
# valeurs manquantes : heures_etude (6) et heures_sommeil (4), les autres variables sont complètes.

# TODO 0.2 : repérer une valeur aberrante dans heures_etude (describe, boxplot). Que faites-vous ? Justifiez.
print(df["heures_etude"].describe())
# la ligne de l'étudiant à 95 h
print(df[df["heures_etude"] > 50])
# moyenne avec et sans cette valeur
print(df["heures_etude"].mean())
print(df[df["heures_etude"] < 50]["heures_etude"].mean())
plt.figure()
sns.boxplot(x=df["heures_etude"], color="steelblue")
plt.title("Heures d'étude par semaine")
plt.xlabel("Heures d'étude par semaine (h)")
plt.show()
# Valeur aberrante : l'étudiant n°18 a 95 h d'étude par semaine, très loin du reste
# (l'étudiant suivant est à 24,9 h). Ça ferait plus de 13 h par jour, alors que sa note (11,29)
# est ordinaire : valeur suspecte.
# Elle tire la moyenne vers le haut (9,24 h avec, 8,95 h sans) ; r et la droite de régression
# ne sont pas robustes aux outliers (cours, ch. 13), donc elle pourrait les fausser.
# Choix : je ne supprime pas la ligne entière, car filière, assiduité et note servent
# aux parties 3 et 4. Je remplace seulement heures_etude par NaN pour cet étudiant ;
# il sera exclu de la régression uniquement.
df.loc[df["id"]==18, "heures_etude"] = np.nan
print(df["heures_etude"].isna().sum())   # nombre de valeurs manquantes
print(df["heures_etude"].max())
print(df.isna().sum())

# TODO 0.3 : construire le tableau d'analyse "d" sans valeurs manquantes sur les variables utilisées
# tableau d'analyse pour les parties 1, 3 et 4 (variables qualitatives + note_stat)
d = df.dropna(subset=["moyenne_bac","note_stat", "filiere", "sexe",
                      "logement","assiduite", "reussite"]).copy()
# tableau pour la régression : on retire aussi les lignes sans heures_etude
d_reg = df.dropna(subset=["heures_etude", "note_stat"]).copy()
print(len(d), len(d_reg))
# d : 300 étudiants, aucune valeur manquante sur les variables des parties 3 et 4.
# d_reg : 293 étudiants (on retire les 6 valeurs manquantes d'origine et la valeur
# aberrante), utilisé seulement pour la régression.
# heures_sommeil n'est pas utilisée, ses valeurs manquantes sont laissées telles quelles.

# %% PARTIE 1 : analyse descriptive (2 pts)
# TODO 1.1 : moyenne, écart-type, min, max de moyenne_bac, heures_etude, note_stat
cols = ["moyenne_bac", "heures_etude", "note_stat"]
print(d[cols].mean())          # moyennes
print(d[cols].std(ddof=0))     # écarts-types (diviseur n, comme dans le cours)
print(d[cols].min())           # minimums
print(d[cols].max())           # maximums
# 1.1 : (écart-type avec diviseur n, comme dans le cours ; heures_etude : 293 étudiants)
# moyenne_bac : moyenne 12,90, σ = 1,32 (CV ≈ 10 %) : étudiants homogènes au bac.
# heures_etude : moyenne 8,95 h, σ = 3,55 h (CV ≈ 40 %) : forte dispersion, de 2,5 h à 24,9 h par semaine.
# note_stat : moyenne 11,10, σ = 2,85 (CV ≈ 26 %), de 2,99 à 20 : dispersion modérée.

# TODO 1.2 : moyenne de note_stat par filière ; effectifs de chaque modalité qualitative
# moyenne de note_stat par filière
print(d.groupby("filiere")["note_stat"].mean())
# effectifs de chaque modalité, pour chaque variable qualitative
for col in ["filiere", "sexe", "logement", "assiduite", "reussite"]:
    print(d[col].value_counts())
    print()
# 1.2 : moyennes : Informatique 12,73 ; Biologie 10,99 ; Chimie 9,90.
# L'écart Informatique-Chimie (~2,8 points) est un premier indice, mais seule l'ANOVA
# (partie 3) dira s'il est significatif ou dû au hasard.
# Effectifs (300 étudiants) : filière (Chimie 114, Biologie 95, Informatique 91),
# sexe (F 165, H 135), logement (Location 117, Famille 103, Cité univ. 80),
# assiduité (Moyenne 117, Forte 114, Faible 69), réussite (Admis 193, Ajourné 107).

# TODO 1.3 : 2 graphiques commentés (histogramme et boxplot par exemple)
# Graphique 1 : histogramme de la note
plt.figure()
sns.histplot(d["note_stat"], bins=10, color="steelblue")
plt.title("Distribution des notes en statistique")
plt.xlabel("Note en statistique (/20)")
plt.ylabel("Effectif (nombre d'étudiants)")
plt.tight_layout()
plt.show()

# Graphique 2 : boxplot de la note par filière
plt.figure()
sns.boxplot(data=d, x="filiere", y="note_stat", order=NOMS_FILIERE, color="steelblue")
plt.title("Note en statistique selon la filière")
plt.xlabel("Filière")
plt.ylabel("Note en statistique (/20)")
plt.tight_layout()
plt.show()
# 1.3 : Histogramme : distribution en cloche, à peu près symétrique (moyenne 11,10 ≈ médiane),
# la majorité des notes entre 8 et 13 ; très peu de notes extrêmes.
# Boxplot : Informatique a la médiane la plus haute (~12,7) et la boîte la plus étroite (IQR ~2,6),
# donc la filière la plus homogène ; Chimie a la médiane la plus basse (~9,7), en dessous du Q1
# d'Informatique. Les moyennes diffèrent selon la filière : à confirmer par l'ANOVA (partie 3).

# %% PARTIE 2 : régression linéaire simple, note_stat ~ heures_etude (6 pts)
# TODO 2.1 : nuage de points. La relation semble-t-elle linéaire ?
plt.figure()
sns.regplot(data=d_reg, x="heures_etude", y="note_stat",
            scatter_kws={"alpha": 0.7}, line_kws={"color": "red"})
plt.title("Note en statistique selon les heures d'étude")
plt.xlabel("Heures d'étude par semaine (h)")
plt.ylabel("Note en statistique (/20)")
plt.tight_layout()
plt.show()
# 2.1 : le nuage montre une relation positive : plus les heures d'étude augmentent,
# plus la note a tendance à augmenter. Les points forment une bande plutôt droite, sans courbure
# visible : un modèle linéaire est raisonnable. Le nuage est assez étalé : la relation est
# présente mais pas parfaite ; r permettra de préciser sa force.
# Attention : ça montre une association, pas une causalité.

# TODO 2.2 : coefficient de corrélation r et son test
x = d_reg["heures_etude"]
y = d_reg["note_stat"]
n = len(d_reg)

# calcul à la main, avec la formule du cours
x_bar = x.mean()
y_bar = y.mean()
num = ((x - x_bar) * (y - y_bar)).sum()                     
den = np.sqrt(((x - x_bar)**2).sum() * ((y - y_bar)**2).sum())
r_main = num / den

# comparaison avec la bibliothèque (donne aussi la p-value)
r_lib, p_r = stats.pearsonr(x, y)

print("r à la main :", r_main)
print("r avec pearsonr :", r_lib)
print("p-value :", p_r)
# H0 : r = 0 ; H1 : r ≠ 0 ; alpha = 0,05.
# r = 0,677 : relation positive modérée, proche de 0,7.
# p ≈ 1,1e-40 < 0,05 : on rejette H0, la corrélation est significative.
# Une p-value très petite ne veut pas dire relation parfaite ni causale.

# TODO 2.3 : estimer la droite (stats.linregress) ; écrire l'équation ; interpréter pente et ordonnée
res = stats.linregress(x, y)
a = res.slope
b = res.intercept
print("Pente a :", a)
print("Ordonnée b :", b)
print(f"note prédite = {a:.3f} x heures_etude + {b:.3f}")
# 2.3 : pente a = 0,544 : une heure d'étude en plus par semaine est associée à environ
# +0,54 point de note en moyenne.
# b = 6,205 : note prédite pour 0 h d'étude, mais 0 h est hors du domaine observé
# (min 2,5 h), donc cette valeur n'a pas vraiment de sens concret.

# TODO 2.4 : R², p-value de la pente, intervalle de confiance de la pente
y_pred = a * x + b

SST = ((y - y_bar)**2).sum()
SSM = ((y_pred - y_bar)**2).sum()
SSR = ((y - y_pred)**2).sum()
R2_main = SSM / SST
R2_lib = res.rvalue**2
print("SST :", SST, "| SSM :", SSM, "| SSR :", SSR)
print("SSM + SSR =", SSM + SSR)
print("R² à la main :", R2_main, "| R² linregress :", R2_lib)

# test de la pente à la main : t = a / SE(a), SE(a) = sqrt(MSE / Sxx), MSE = SSR / (n - 2)
Sxx = ((x - x_bar)**2).sum()
ddl_reg = n - 2
MSE = SSR / ddl_reg
se_pente = np.sqrt(MSE / Sxx)
t_pente = a / se_pente
p_pente_main = 2 * stats.t.sf(abs(t_pente), ddl_reg)
print("SE(a) =", se_pente, "| t =", t_pente)
print("p-value à la main :", p_pente_main, "| p-value linregress :", res.pvalue)

# intervalle de confiance à 95 % de la pente
t_crit = stats.t.ppf(1 - ALPHA / 2, ddl_reg)
ic_bas = a - t_crit * se_pente
ic_haut = a + t_crit * se_pente
print(f"IC 95 % de la pente : [{ic_bas:.3f} ; {ic_haut:.3f}]")
# 2.4 : H0 : pente = 0 ; H1 : pente ≠ 0 ; alpha = 0,05.
# p < 0,05 : on rejette H0, la pente est significativement non nulle.
# R² ≈ 0,459 : environ 46 % de la variation des notes est expliquée par les heures d'étude ;
# les 54 % restants viennent d'autres facteurs.
# L'IC 95 % ne contient pas 0, ce qui confirme le test de la pente.

# TODO 2.5 : retrouver pente et ordonnée "à la main" (formules du cours) et comparer
cov_xy = ((x - x_bar) * (y - y_bar)).mean()
var_x = ((x - x_bar)**2).mean()
a_main = cov_xy / var_x
b_main = y_bar - a_main * x_bar
print("a à la main :", a_main, "| a linregress :", a)
print("b à la main :", b_main, "| b linregress :", b)
print("Identiques ?", np.isclose(a_main, a), np.isclose(b_main, b))
# 2.5 : formules du cours : a = Cov(X,Y) / Var(X) et b = y_bar - a * x_bar.
# Les résultats sont identiques à linregress (le 1/n de Cov et Var s'annule dans le rapport).

# TODO 2.6 : prédire la note pour 10 h d'étude par semaine ; peut-on prédire pour 40 h ? pourquoi ?
y_10 = a * 10 + b
y_40 = a * 40 + b
print("Note prédite pour 10 h :", y_10)
print("Note prédite pour 40 h :", y_40)
print("Heures observées :", x.min(), "à", x.max())
# 2.6 : pour 10 h, la note prédite est environ 11,65/20 ; 10 h est dans le domaine observé,
# donc la prédiction est correcte.
# Pour 40 h, la prédiction dépasse 20 et 40 h est hors du domaine observé (max ~25 h) :
# c'est de l'extrapolation, on ne peut pas la faire car rien ne dit que la relation reste
# linéaire à 40 h.

# TODO 2.7 : résidus : graphique résidus vs ajustées, QQ-plot, test de Shapiro ; conditions respectées ?
residus = y - y_pred
print("Somme des résidus :", residus.sum())
print("Moyenne des résidus :", residus.mean())

plt.figure()
plt.scatter(y_pred, residus, alpha=0.7)
plt.axhline(0, color="red")
plt.title("Résidus en fonction des valeurs ajustées")
plt.xlabel("Note prédite (/20)")
plt.ylabel("Résidu = note observée - note prédite")
plt.tight_layout()
plt.show()

plt.figure()
stats.probplot(residus, dist="norm", plot=plt)
plt.title("QQ-plot des résidus")
plt.tight_layout()
plt.show()

stat_sh, p_sh = stats.shapiro(residus)
print("Shapiro : statistique =", stat_sh, "| p-value =", p_sh)
# 2.7 : H0 : les résidus suivent une loi normale ; H1 : ils ne la suivent pas.
# La somme des résidus est ≈ 0, comme attendu avec les moindres carrés.
# Résidus vs ajustées : pas de forme particulière, dispersion à peu près constante.
# QQ-plot : points proches de la droite. Shapiro : p > 0,05, on ne rejette pas H0.
# Les conditions (linéarité, variance constante, normalité) sont raisonnablement respectées,
# même si les tests seuls ne garantissent rien.

# BONUS 2.8 : régression multiple (heures_etude + moyenne_bac) avec scikit-learn ou statsmodels ; comparer les R²
X = np.column_stack([np.ones(len(d_reg)), d_reg["heures_etude"], d_reg["moyenne_bac"]])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
b0, b1, b2 = coef
print(f"note prédite = {b1:.3f} x heures_etude + {b2:.3f} x moyenne_bac + {b0:.3f}")

y_pred2 = X @ coef
SSM2 = ((y_pred2 - y_bar)**2).sum()
SSR2 = ((y - y_pred2)**2).sum()
R2_multi = SSM2 / SST
print("SSM + SSR =", SSM2 + SSR2, "| SST =", SST)
print("R² simple :", R2_main, "| R² multiple :", R2_multi)
# 2.8 : le R² passe de 0,459 à 0,511, soit un gain d'environ 5 points.
# La moyenne au bac apporte une amélioration modeste ; ça reste une association, pas une causalité.

# %% PARTIE 3 : ANOVA à un facteur, note_stat ~ filiere (5 pts)
# TODO 3.1 : H0 et H1 ; boxplot de la note par filière
# H0 : mu_Biologie = mu_Chimie = mu_Informatique
# H1 : au moins une moyenne diffère ; alpha = 0,05.
plt.figure()
sns.boxplot(data=d, x="filiere", y="note_stat", order=NOMS_FILIERE, color="steelblue")
plt.title("Note en statistique selon la filière")
plt.xlabel("Filière")
plt.ylabel("Note en statistique (/20)")
plt.tight_layout()
plt.show()
# 3.1 : le boxplot suggère qu'Informatique a les notes les plus hautes et Chimie les plus basses.
# L'ANOVA dira si ces différences sont significatives.

# TODO 3.2 : vérifier les conditions : normalité par groupe (Shapiro), égalité des variances (Levene)
groupes = [d.loc[d["filiere"] == f, "note_stat"] for f in NOMS_FILIERE]
for f, g in zip(NOMS_FILIERE, groupes):
    stat, p = stats.shapiro(g)
    print(f, "n =", len(g), "| Shapiro p =", round(p, 3))
stat_l, p_l = stats.levene(*groupes)
print("Levene : p =", round(p_l, 3))
print(d.groupby("filiere")["note_stat"].var())
# 3.2 : indépendance : les 300 étudiants sont distincts et chacun dans une seule filière.
# Normalité : Shapiro ne rejette pas H0 dans les 3 groupes (p > 0,05).
# Homogénéité : Levene ne rejette pas l'égalité des variances (p > 0,05).
# Les conditions sont raisonnablement respectées, on peut appliquer l'ANOVA.

# TODO 3.3 : calculer SC_entre, SC_intra, CM, F, ddl à la main puis comparer avec stats.f_oneway
c = len(groupes)
N = len(d)
G = d["note_stat"].mean()

SS_btw = sum(len(g) * (g.mean() - G)**2 for g in groupes)
SS_wi = sum(((g - g.mean())**2).sum() for g in groupes)
SS_tot = ((d["note_stat"] - G)**2).sum()

ddl_btw = c - 1
ddl_wi = N - c
MS_btw = SS_btw / ddl_btw
MS_wi = SS_wi / ddl_wi
F_main = MS_btw / MS_wi

print("G =", G)
print("SS_btw =", SS_btw, "| SS_wi =", SS_wi, "| SS_tot =", SS_tot)
print("SS_btw + SS_wi =", SS_btw + SS_wi)
print("ddl =", ddl_btw, ddl_wi)
print("MS_btw =", MS_btw, "| MS_wi =", MS_wi, "| F =", F_main)

F_lib, p_lib = stats.f_oneway(*groupes)
print("f_oneway : F =", F_lib, "| p =", p_lib)
# 3.3 : SC_entre + SC_intra = SC_tot, et le F à la main est identique à celui de f_oneway.

# TODO 3.4 : F critique (stats.f.ppf) ; décision par comparaison F / F critique ET par la p-value
F_crit = stats.f.ppf(1 - ALPHA, ddl_btw, ddl_wi)
print("F critique =", F_crit)
print("Décision par F :", "rejet de H0" if F_main > F_crit else "on ne rejette pas H0")
print("Décision par p :", "rejet de H0" if p_lib <= ALPHA else "on ne rejette pas H0")
# 3.4 : F > F critique et p < 0,05 : on rejette H0 (les deux méthodes donnent la même décision).
# La note en statistique diffère selon la filière.

# TODO 3.5 : taille d'effet η² ; interprétation
eta2 = SS_btw / SS_tot
print("Eta² =", eta2)
# 3.5 : η² ≈ 0,167 : environ 17 % de la variation des notes est associée à la filière.
# Effet moyen à grand : la filière compte, mais elle n'explique pas tout.

# TODO 3.6 : comparaisons par paires (stats.tukey_hsd) : quelles filières diffèrent ?
res_tukey = stats.tukey_hsd(*groupes)
print(res_tukey)
# 3.6 : les trois paires diffèrent significativement au seuil de 5 %.
# Ordre des moyennes : Informatique > Biologie > Chimie.
# Tukey dit quelles paires diffèrent, mais ça ne prouve pas de causalité.

# BONUS 3.7 : test non paramétrique (stats.kruskal) ; conclusion identique ?
H_kw, p_kw = stats.kruskal(*groupes)
print("ANOVA :", F_lib, p_lib)
print("Kruskal-Wallis :", H_kw, p_kw)
# 3.7 : Kruskal-Wallis donne la même conclusion que l'ANOVA : la note diffère selon la filière.
# Il ne dit pas quelles paires diffèrent (c'est le rôle de Tukey).

# %% PARTIE 4 : khi-2 d'indépendance (5 pts)
# Deux couples à tester : (logement, assiduite) et (sexe, filiere)
# Pour CHAQUE couple, on utilise la fonction ci-dessous (TODO 4.1 à 4.6).
def khi2(var_ligne, var_colonne):
    # TODO 4.1 : tableau croisé observé (pd.crosstab)
    O = pd.crosstab(d[var_ligne], d[var_colonne])
    print(f"\nTableau observé : {var_ligne} / {var_colonne}")
    print(O)

    # TODO 4.2 : effectifs théoriques E = total ligne x total colonne / N
    tot_ligne = O.sum(axis=1)
    tot_col = O.sum(axis=0)
    N = O.to_numpy().sum()
    E = pd.DataFrame(np.outer(tot_ligne, tot_col) / N, index=O.index, columns=O.columns)
    print("\nEffectifs théoriques E :")
    print(E.round(2))

    # TODO 4.3 : contribution de chaque cellule (O-E)²/E, puis le χ² total
    contributions = (O - E)**2 / E
    chi2_main = contributions.to_numpy().sum()
    print("\nContributions (O-E)²/E :")
    print(contributions.round(3))
    print("chi² à la main =", chi2_main)

    # TODO 4.4 : ddl, χ² critique, p-value ; comparer avec stats.chi2_contingency
    ddl = (O.shape[0] - 1) * (O.shape[1] - 1)
    chi2_crit = stats.chi2.ppf(1 - ALPHA, ddl)
    p_main = stats.chi2.sf(chi2_main, ddl)
    chi2_lib, p_lib, ddl_lib, E_lib = stats.chi2_contingency(O, correction=False)
    print("\nddl =", ddl, "| chi² critique =", chi2_crit, "| p-value =", p_main)
    print("chi2_contingency : chi² =", chi2_lib, "| p =", p_lib, "| ddl =", ddl_lib)

    # TODO 4.5 : vérifier la condition E >= 5 ; décision ; conclusion en une phrase
    min_E = E.to_numpy().min()
    condition_E = min_E >= 5
    print("Plus petit E =", min_E, "| condition E >= 5 :", condition_E)
    if not condition_E:
        print("Attention : la condition E >= 5 n'est pas respectée.")
    else:
        print("Décision par chi² :", "rejet de H0" if chi2_main > chi2_crit else "on ne rejette pas H0")
        print("Décision par p :", "rejet de H0" if p_main <= ALPHA else "on ne rejette pas H0")

    # TODO 4.6 : V de Cramér ; graphique en barres empilées en pourcentages
    V = np.sqrt(chi2_main / (N * min(O.shape[0] - 1, O.shape[1] - 1)))
    print("V de Cramér =", V)

    pourcentages = pd.crosstab(d[var_ligne], d[var_colonne], normalize="index") * 100
    ax = pourcentages.plot(kind="bar", stacked=True)
    ax.set_title(f"{var_colonne} selon {var_ligne} (% par ligne)")
    ax.set_xlabel(var_ligne)
    ax.set_ylabel("Pourcentage (%)")
    ax.legend(title=var_colonne, loc="upper left", bbox_to_anchor=(1, 1))
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    return O, E, chi2_main, p_main, V

# Couple 1 : logement et assiduité
# H0 : les deux variables sont indépendantes ; H1 : elles sont liées ; alpha = 0,05.
resultat_logement = khi2("logement", "assiduite")
# 4.x (couple 1) : chi² ≈ 42,22, ddl = 4, p < 0,05 : on rejette H0 (E >= 5 respecté).
# Le logement et l'assiduité sont liés dans cet échantillon.
# V de Cramér ≈ 0,27 : association d'intensité modérée.

# Couple 2 : sexe et filière
# H0 : les deux variables sont indépendantes ; H1 : elles sont liées ; alpha = 0,05.
resultat_sexe = khi2("sexe", "filiere")
# 4.x (couple 2) : chi² ≈ 1,64, ddl = 2, p > 0,05 : on ne rejette pas H0.
# On n'a pas de preuve d'un lien entre sexe et filière.
# Attention : ne pas rejeter H0 ne prouve pas que les variables sont indépendantes.

# Question de réflexion : pourquoi un khi-2 significatif ne prouve-t-il pas une relation de cause à effet ?
# Le khi-2 teste seulement si deux variables sont liées, pas si l'une provoque l'autre.
# Le lien peut venir d'une 3e variable (ex. : le niveau d'étude ou le temps de trajet pour
# logement et assiduité) ou le sens peut être inverse. Seule une expérience contrôlée
# permet de parler de cause.

# %% PARTIE 5 : synthèse (clarté, 0 pt ici, évalué dans le rapport)
# Rédigez dans le rapport une conclusion de 10 lignes reliant les trois méthodes.
# Idées pour la conclusion : la régression montre que les heures d'étude sont liées à la note
# (r = 0,68, R² = 0,46) ; l'ANOVA montre que la note dépend aussi de la filière
# (η² = 0,17, Informatique > Biologie > Chimie) ; le khi-2 montre un lien entre logement et
# assiduité (V = 0,27) mais pas entre sexe et filière. Dans les trois cas, on parle
# d'association et pas de causalité.