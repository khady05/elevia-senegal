"""Tests automatiques du module core.py. Lancer : python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    return core.charger_panel()


@pytest.fixture(scope="module")
def modele(panel):
    return core.entrainer_modele(panel)


# ---------------------------------------------------------------- données
def test_panel_sans_doublon_et_taux_possibles(panel):
    assert len(panel) == 98
    assert not panel.duplicated(["Année", "Région", "Espece"]).any()
    assert (panel.effectif > 0).all()
    assert panel.tx_mortalite.between(0, 100).all()


def test_formule_mortalite(panel):
    recalcul = 100 * panel.morts / panel.effectif
    assert np.allclose(recalcul, panel.tx_mortalite)


# ---------------------------------------------------------------- conversion et contrôles
def test_conversion_troupeau():
    t = core.taux_depuis_troupeau(20, 10, 6, 3, 0, 1)
    assert t["tx_natalite"] == pytest.approx(60)
    assert t["tx_exploitation"] == pytest.approx(15)
    assert t["tx_achat"] == pytest.approx(5)


def test_effectif_nul_refuse():
    with pytest.raises(ValueError):
        core.taux_depuis_troupeau(0, 1, 1, 1, 1, 1)


def test_valeur_inconnue_donne_nan():
    t = core.taux_depuis_troupeau(20, 10, None, 3, None, 1)
    assert math.isnan(t["tx_natalite"]) and math.isnan(t["part_transhumance"])


def test_controles_de_coherence():
    err, _ = core.valider_troupeau(20, 25, 5, 0, 0, 0)
    assert any("femelles" in e for e in err)
    err, _ = core.valider_troupeau(20, 10, 5, 0, 30, 0)
    assert any("transhumance" in e for e in err)
    err, av = core.valider_troupeau(20, 10, 25, 0, 0, 0)
    assert not err and av
    assert core.valider_troupeau(20, 10, 6, 3, 0, 1) == ([], [])


# ---------------------------------------------------------------- modèle
def test_prediction_et_imputation_visible(modele):
    pipe, _ = modele
    p, imputees = core.predire(pipe, "KOLDA", "Caprins", {"taille_moy": 5.4})
    assert p >= 0
    assert set(imputees) == {"tx_natalite", "tx_exploitation", "part_transhumance", "tx_achat"}


def test_region_inconnue_ne_plante_pas(modele):
    pipe, _ = modele
    p, _ = core.predire(pipe, "REGION_INCONNUE", "Ovins", {"taille_moy": 10})
    assert p >= 0


def test_pas_de_fuite_imputation(panel):
    """Les médianes d'imputation ne dépendent que des données d'apprentissage."""
    train = panel[panel.Année < 2022]
    pipe = core.construire_pipeline().fit(train[core.FEATS + ["Espece", "Région"]], train.tx_mortalite)
    stats = pipe.named_steps["prep"].named_transformers_["num"].statistics_
    assert np.allclose(stats, train[core.FEATS].median().values)


# ---------------------------------------------------------------- seuils
def test_seuils_et_regle_stricte(modele):
    _, seuils = modele
    o, r = seuils.loc["Bovins", "orange"], seuils.loc["Bovins", "rouge"]
    assert core.niveau_alerte(o, "Bovins", seuils) == "vert"
    assert core.niveau_alerte(o + 0.01, "Bovins", seuils) == "orange"
    assert core.niveau_alerte(r, "Bovins", seuils) == "orange"
    assert core.niveau_alerte(r + 0.01, "Bovins", seuils) == "rouge"


# ---------------------------------------------------------------- simulation
def test_simulation_reproduit_le_memoire():
    r = core.simuler(core.charger_simulation(), 0.2, core.PRIX_DEFAUT)
    assert round(r["sauves_ia"]) == 133553
    assert round(r["sauves_hasard"]) == 97107
    assert r["valeur_ia"] / 1e9 == pytest.approx(9.29, abs=0.01)


def test_simulation_meme_couverture():
    sim = core.charger_simulation()
    r = core.simuler(sim, 0.2, core.PRIX_DEFAUT)
    assert r["sauves_hasard"] == pytest.approx(sim.morts.sum() * r["part_effectif_cible"] * 0.2)


def test_reduction_nulle():
    r = core.simuler(core.charger_simulation(), 0.0, core.PRIX_DEFAUT)
    assert r["sauves_ia"] == 0 and r["valeur_ia"] == 0


def test_prix_manquant_refuse():
    with pytest.raises(ValueError):
        core.simuler(core.charger_simulation(), 0.2, {"Ovins": 74500, "Caprins": None, "Bovins": 185500})


def test_fichier_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA", tmp_path)
    with pytest.raises(FileNotFoundError):
        core.charger_panel()
