"""Entraîne le modèle de l'application et le sauvegarde avec sa fiche de traçabilité.

Usage : python train.py
Sortie : models/modele.joblib et models/metadata.json
Render exécute ce script pendant la construction (voir render.yaml), avec les mêmes
versions de bibliothèques que l'application.
"""
import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

import core


def main():
    panel = core.charger_panel()
    pipe, seuils = core.entrainer_modele(panel)
    core.MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, core.MODELS / "modele.joblib")
    fichier = core.DATA / "panel_2020_2022.csv"
    perf22, perf24, _ = core.charger_perf()
    meta = {
        "date_entrainement": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "donnees": fichier.name,
        "sha256_donnees": hashlib.sha256(fichier.read_bytes()).hexdigest(),
        "observations": int(len(panel)),
        "annees": sorted(int(a) for a in panel["Année"].unique()),
        "variables": core.FEATS + ["Espece", "Région"],
        "modele": "GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05)",
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seuils": {e: {"orange": float(r.orange), "rouge": float(r.rouge)} for e, r in seuils.iterrows()},
        "regle_seuils": "orange si mortalité estimée > médiane 2020-2022 de l'espèce ; rouge si > 3e quartile",
        "performances_test_2022": perf22.round(3).to_dict(orient="records"),
        "performances_test_2024": perf24.round(3).to_dict(orient="records"),
    }
    (core.MODELS / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modèle sauvegardé : {len(panel)} observations, scikit-learn {sklearn.__version__}")


if __name__ == "__main__":
    main()
