"""Fonctions de données et de modèle de l'application (sans interface).

Toutes les données proviennent de l'Enquête Agricole Annuelle (DAPSA) et sont
stockées dans le dossier data/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).parent / "data"
MODELS = Path(__file__).parent / "models"
ESPECES = ["Bovins", "Ovins", "Caprins"]
FEATS = ["tx_natalite", "tx_exploitation", "part_transhumance", "tx_achat", "taille_moy"]
LABELS = {
    "taille_moy": "Taille moyenne du troupeau",
    "part_transhumance": "Part en transhumance",
    "tx_natalite": "Taux de natalité",
    "tx_exploitation": "Taux d'exploitation",
    "tx_achat": "Taux d'achat",
    "Région": "Région",
    "Espèce": "Espèce",
}
# Prix par tête (FCFA) : IPAR (2023) pour ovins et caprins, Sow et al. (2021) pour bovins
PRIX_DEFAUT = {"Ovins": 74_500, "Caprins": 47_500, "Bovins": 185_500}


def charger_panel() -> pd.DataFrame:
    return pd.read_csv(DATA / "panel_2020_2022.csv")


def charger_2024() -> pd.DataFrame:
    return pd.read_csv(DATA / "indicateurs_2024.csv")


def charger_economie() -> pd.DataFrame:
    return pd.read_csv(DATA / "economie_2021.csv")


def charger_simulation() -> pd.DataFrame:
    return pd.read_csv(DATA / "simulation_base_2022.csv")


def charger_perf():
    return (pd.read_csv(DATA / "perf_2022.csv"), pd.read_csv(DATA / "perf_2024.csv"),
            pd.read_csv(DATA / "importance.csv", index_col=0))


def indicateurs_ponderes(panel: pd.DataFrame, by) -> pd.DataFrame:
    """Taux pondérés : somme des numérateurs / somme des dénominateurs."""
    g = panel.groupby(by).agg(effectif=("effectif", "sum"), morts=("morts", "sum"),
                              nes=("nes", "sum"), femelles=("femelles", "sum"),
                              vendus=("vendus", "sum"), abattus=("abattus", "sum"),
                              transhum=("transhum", "sum")).reset_index()
    g["Mortalité (%)"] = 100 * g.morts / g.effectif
    g["Natalité (%)"] = 100 * g.nes / g.femelles.replace(0, np.nan)
    g["Exploitation (%)"] = 100 * (g.vendus + g.abattus) / g.effectif
    g["Transhumance (%)"] = 100 * g.transhum / g.effectif
    return g


def construire_pipeline() -> Pipeline:
    """Prétraitement et modèle dans un seul Pipeline : les médianes d'imputation sont
    calculées uniquement sur les données passées à fit (jamais sur des données de test)."""
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), FEATS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Espece", "Région"]),
    ])
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                   random_state=42)
    return Pipeline([("prep", prep), ("model", gb)])


def calculer_seuils(panel: pd.DataFrame) -> pd.DataFrame:
    """Seuils statistiques (et non vétérinaires) : médiane et 3e quartile par espèce."""
    seuils = panel.groupby("Espece").tx_mortalite.quantile([0.5, 0.75]).unstack()
    seuils.columns = ["orange", "rouge"]
    return seuils


def entrainer_modele(panel: pd.DataFrame):
    """Gradient boosting entraîné sur 2020-2022 (mêmes réglages que dans le mémoire)."""
    pipe = construire_pipeline().fit(panel[FEATS + ["Espece", "Région"]], panel["tx_mortalite"])
    return pipe, calculer_seuils(panel)


def charger_modele(panel: pd.DataFrame):
    """Charge le modèle sauvegardé par train.py ; sinon l'entraîne (même résultat)."""
    import joblib
    import sklearn
    chemin, meta = MODELS / "modele.joblib", MODELS / "metadata.json"
    if chemin.exists() and meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("sklearn") == sklearn.__version__:
            pipe = joblib.load(chemin)
            seuils = pd.DataFrame(info["seuils"]).T[["orange", "rouge"]]
            return pipe, seuils, info
    pipe, seuils = entrainer_modele(panel)
    return pipe, seuils, {"origine": "entraîné au démarrage", "sklearn": sklearn.__version__}


def predire(pipe, region, espece, valeurs: dict):
    """Mortalité estimée (%) et liste des variables imputées (valeur inconnue)."""
    ligne = pd.DataFrame([{f: valeurs.get(f, np.nan) for f in FEATS} | {"Espece": espece, "Région": region}])
    ligne[FEATS] = ligne[FEATS].astype(float)
    imputees = [f for f in FEATS if pd.isna(ligne.loc[0, f])]
    medianes = dict(zip(FEATS, pipe.named_steps["prep"].named_transformers_["num"].statistics_))
    return float(max(pipe.predict(ligne)[0], 0.0)), {f: medianes[f] for f in imputees}


def niveau_alerte(mortalite: float, espece: str, seuils: pd.DataFrame) -> str:
    """Règle stricte : une valeur égale au seuil reste au niveau inférieur."""
    if mortalite > seuils.loc[espece, "rouge"]:
        return "rouge"
    if mortalite > seuils.loc[espece, "orange"]:
        return "orange"
    return "vert"


def valider_troupeau(effectif, femelles, naissances, ventes_abattages, transhumance, achats):
    """Contrôles de cohérence. Renvoie (erreurs bloquantes, avertissements).
    Une valeur None signifie « inconnue » et n'est pas contrôlée."""
    erreurs, alertes = [], []
    if effectif is None or effectif <= 0:
        erreurs.append("L'effectif total doit être strictement positif.")
        return erreurs, alertes
    for nom, v in [("femelles", femelles), ("naissances", naissances), ("ventes et abattages", ventes_abattages),
                   ("animaux en transhumance", transhumance), ("achats", achats)]:
        if v is not None and v < 0:
            erreurs.append(f"Le nombre de {nom} ne peut pas être négatif.")
    if femelles is not None and femelles > effectif:
        erreurs.append("Le nombre de femelles ne peut pas dépasser l'effectif total.")
    if transhumance is not None and transhumance > effectif:
        erreurs.append("Les animaux en transhumance ne peuvent pas dépasser l'effectif total.")
    if naissances is not None and femelles is not None and femelles > 0 and naissances > 2 * femelles:
        alertes.append("Plus de deux naissances par femelle sur l'année : vérifiez la saisie.")
    if ventes_abattages is not None and ventes_abattages > effectif:
        alertes.append("Les ventes et abattages dépassent l'effectif actuel : possible si le troupeau a "
                       "beaucoup diminué, mais vérifiez la saisie.")
    if achats is not None and achats > effectif:
        alertes.append("Les achats dépassent l'effectif actuel : vérifiez la saisie.")
    return erreurs, alertes


def taux_depuis_troupeau(effectif, femelles, naissances, ventes_abattages, transhumance, achats):
    """Convertit les chiffres bruts d'un troupeau en taux (%) attendus par le modèle.
    Une valeur None (inconnue) donne un taux manquant, imputé ensuite et signalé."""
    if effectif is None or effectif <= 0:
        raise ValueError("L'effectif doit être positif.")
    taux = lambda v: np.nan if v is None else 100 * v / effectif
    return {
        "taille_moy": float(effectif),
        "tx_natalite": (100 * naissances / femelles
                        if naissances is not None and femelles not in (None, 0) else np.nan),
        "tx_exploitation": taux(ventes_abattages),
        "part_transhumance": taux(transhumance),
        "tx_achat": taux(achats),
    }


def simuler(sim: pd.DataFrame, reduction: float, prix: dict) -> dict:
    """Compare un ciblage par IA à un ciblage au hasard couvrant la même part du cheptel.

    Le ciblage au hasard n'est pas tiré au sort : on calcule son espérance mathématique.
    Si une part q du cheptel est traitée au hasard, on s'attend à y trouver une part q des
    morts ; la même réduction s'applique. Les deux stratégies ont donc la même couverture,
    la même réduction et la même population. Un prix manquant déclenche une erreur."""
    manquants = set(sim.Espece) - {e for e, v in prix.items() if v is not None and v > 0}
    if manquants:
        raise ValueError(f"Prix manquant ou nul pour : {', '.join(sorted(manquants))}")
    s = sim.copy()
    s["evites"] = np.where(s.alerte_prevue, s.morts * reduction, 0.0)
    s["valeur"] = s.evites * s.Espece.map(prix)
    part_cible = s.loc[s.alerte_prevue, "effectif"].sum() / s.effectif.sum()
    hasard = s.morts.sum() * part_cible * reduction
    ia = s.evites.sum()
    return {
        "morts_total": s.morts.sum(),
        "part_effectif_cible": part_cible,
        "part_morts_couverte": s.loc[s.alerte_prevue, "morts"].sum() / s.morts.sum(),
        "sauves_ia": ia,
        "sauves_hasard": hasard,
        "gain": ia - hasard,
        "valeur_ia": s.valeur.sum(),
        "par_espece": s.groupby("Espece")[["evites", "valeur"]].sum(),
    }
