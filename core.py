"""Fonctions de données et de modèle de l'application (sans interface).

Toutes les données proviennent de l'Enquête Agricole Annuelle (DAPSA) et sont
stockées dans le dossier data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

DATA = Path(__file__).parent / "data"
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


def _matrice(df: pd.DataFrame, colonnes=None, medianes=None):
    X = pd.get_dummies(df[FEATS + ["Espece", "Région"]], columns=["Espece", "Région"], dtype=float)
    if medianes is not None:
        X[FEATS] = X[FEATS].fillna(medianes)
    if colonnes is not None:
        X = X.reindex(columns=colonnes, fill_value=0.0)
    return X


def entrainer_modele(panel: pd.DataFrame):
    """Gradient boosting entraîné sur 2020-2022 (mêmes réglages que dans le mémoire)."""
    medianes = panel[FEATS].median()
    X = _matrice(panel, medianes=medianes)
    y = panel["tx_mortalite"]
    modele = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                       random_state=42).fit(X, y)
    seuils = panel.groupby("Espece").tx_mortalite.quantile([0.5, 0.75]).unstack()
    seuils.columns = ["orange", "rouge"]
    return modele, list(X.columns), medianes, seuils


def predire(modele, colonnes, medianes, region, espece, valeurs: dict) -> float:
    ligne = pd.DataFrame([{**valeurs, "Espece": espece, "Région": region}])
    for f in FEATS:
        ligne[f] = ligne[f].astype(float) if f in ligne else np.nan
    X = _matrice(ligne, colonnes=colonnes, medianes=medianes)
    return float(max(modele.predict(X)[0], 0.0))


def niveau_alerte(mortalite: float, espece: str, seuils: pd.DataFrame) -> str:
    if mortalite > seuils.loc[espece, "rouge"]:
        return "rouge"
    if mortalite > seuils.loc[espece, "orange"]:
        return "orange"
    return "vert"


def taux_depuis_troupeau(effectif, femelles, naissances, ventes_abattages, transhumance, achats):
    """Convertit les chiffres bruts d'un troupeau en taux (%) attendus par le modèle."""
    if effectif <= 0:
        raise ValueError("L'effectif doit être positif.")
    return {
        "taille_moy": float(effectif),
        "tx_natalite": 100 * naissances / femelles if femelles > 0 else np.nan,
        "tx_exploitation": 100 * ventes_abattages / effectif,
        "part_transhumance": 100 * transhumance / effectif,
        "tx_achat": 100 * achats / effectif,
    }


def simuler(sim: pd.DataFrame, reduction: float, prix: dict) -> dict:
    """Compare un ciblage par IA à un ciblage au hasard du même nombre d'animaux."""
    s = sim.copy()
    s["evites"] = np.where(s.alerte_prevue, s.morts * reduction, 0.0)
    s["valeur"] = s.evites * s.Espece.map(prix).fillna(0)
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
