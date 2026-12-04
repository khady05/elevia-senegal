# Scripts d'analyse du mémoire

Scripts qui produisent les résultats présentés dans le mémoire, à partir des fichiers de la DAPSA
(portail senegal.opendataforafrica.org). Les placer dans le même dossier que les données.

| Script | Rôle | Données d'entrée |
|---|---|---|
| analyse_eaa_mortalite.py | Panel 2020-2022, indicateurs, comparaison des modèles (test 2022), importance des variables, alertes, figures | EAA_2017_2022_T2_3_Flux_et_effectifs_des_animaux.xlsx |
| audit_modele.py | Pipeline sans fuite, validation glissante (2021 et 2022), règle alternative pour les flux non publiés | même fichier |
| test_2024.py | Vérification exploratoire sur 2024 | EAA_2024_flux_et_effectifs.csv, panel_ruminants_2020_2022.csv |
| prevision_decalee.py | Variante prévisionnelle (informations de l'année précédente) et persistance | panel_ruminants_2020_2022.csv, indicateurs_2024.csv |
| economie_2021.py | Coûts, revenus et marges de l'élevage par région | EAA_2021_couts_et_revenus.csv, panel_ruminants_2020_2022.csv |
