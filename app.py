"""ÉlevIA Sénégal – application de gestion prédictive de la mortalité des ruminants.

Démonstrateur réalisé dans le cadre d'un mémoire de fin d'études.
Données : Enquête Agricole Annuelle (DAPSA), 2020-2024.
Lancement local : streamlit run app.py
"""
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="ÉlevIA Sénégal", page_icon="🐄", layout="wide")


@st.cache_data
def donnees():
    return (core.charger_panel(), core.charger_2024(), core.charger_economie(),
            core.charger_simulation(), *core.charger_perf())


@st.cache_resource
def modele(panel):
    return core.entrainer_modele(panel)


panel, ind24, eco, sim, perf22, perf24, imp = donnees()
mod, colonnes, medianes, seuils = modele(panel)
REGIONS = sorted(panel["Région"].unique())
COULEURS = {"vert": "#2e7d32", "orange": "#ef6c00", "rouge": "#c62828"}
MESSAGES = {
    "vert": "Risque normal : surveillance habituelle.",
    "orange": "Risque élevé : renforcer le suivi sanitaire et vérifier la vaccination.",
    "rouge": "Risque très élevé : intervention préventive recommandée (vaccination, soins, alimentation).",
}


def fmt(n, dec=0):
    return f"{n:,.{dec}f}".replace(",", " ").replace(".", ",")


st.sidebar.title("ÉlevIA Sénégal")
st.sidebar.caption("Gestion prédictive de la mortalité des ruminants")
page = st.sidebar.radio("Navigation", ["Tableau de bord", "Prédiction et alerte",
                                       "Simulateur de pertes", "À propos"])
st.sidebar.divider()
st.sidebar.caption("Données : Enquête Agricole Annuelle (DAPSA), 2020-2024. "
                   "Démonstrateur académique : les résultats sont indicatifs.")

# ---------------------------------------------------------------- Tableau de bord
if page == "Tableau de bord":
    st.title("Tableau de bord de la performance des élevages")
    st.write("Indicateurs moyens des exploitations familiales d'élevage, par espèce, "
             "région et année (bovins, ovins, caprins).")
    c1, c2 = st.columns(2)
    espece = c1.selectbox("Espèce", core.ESPECES)
    annee = c2.selectbox("Année", [2022, 2021, 2020, 2024])

    if annee == 2024:
        d = ind24[ind24.Espece == espece].rename(columns={
            "tx_mortalite": "Mortalité (%)", "tx_natalite": "Natalité (%)",
            "tx_exploitation": "Exploitation (%)"})
        st.info("2024 : la DAPSA publie des moyennes par ménage éleveur ; certaines régions "
                "ne sont pas renseignées.")
        nat = None
    else:
        d = core.indicateurs_ponderes(panel[(panel.Espece == espece) & (panel.Année == annee)],
                                      ["Région"])
        nat = core.indicateurs_ponderes(panel[(panel.Espece == espece) & (panel.Année == annee)],
                                        ["Espece"]).iloc[0]

    if nat is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mortalité", f"{fmt(nat['Mortalité (%)'], 1)} %")
        k2.metric("Natalité", f"{fmt(nat['Natalité (%)'], 1)} %")
        k3.metric("Taux d'exploitation", f"{fmt(nat['Exploitation (%)'], 1)} %")
        k4.metric("Morts dans l'année", fmt(nat["morts"]))

    st.subheader(f"Taux de mortalité par région – {espece}, {annee}")
    graph = d.dropna(subset=["Mortalité (%)"]).set_index("Région")["Mortalité (%)"].sort_values()
    st.bar_chart(graph, horizontal=True, color="#c62828", y_label="Mortalité (%)")

    st.subheader("Évolution nationale de la mortalité")
    evol = core.indicateurs_ponderes(panel, ["Année", "Espece"]).pivot(
        index="Année", columns="Espece", values="Mortalité (%)")
    evol.index = evol.index.astype(str)
    st.line_chart(evol, y_label="Mortalité (%)")

    with st.expander("Voir le tableau détaillé"):
        cols = [c for c in ["Région", "Mortalité (%)", "Natalité (%)", "Exploitation (%)",
                            "Transhumance (%)"] if c in d.columns]
        st.dataframe(d[cols].round(1), hide_index=True, use_container_width=True)

    st.subheader("Rentabilité de l'élevage par région (2021)")
    e = eco[eco["type-de-producteur"] == "Tous les producteurs confondus"].copy()
    e = e[e.region != "SENEGAL"].set_index("region")
    e["Taux de marge (%)"] = e.tx_marge
    st.bar_chart(e["Taux de marge (%)"].sort_values(), horizontal=True, color="#2e7d32",
                 y_label="Taux de marge (%)")
    st.caption("Source : EAA 2021, coûts et revenus agricoles (DAPSA). Le coût de la "
               "main-d'œuvre n'étant pas renseigné par région, les marges sont surestimées.")

# ---------------------------------------------------------------- Prédiction
elif page == "Prédiction et alerte":
    st.title("Prédiction de la mortalité et niveau d'alerte")
    mode = st.radio("Que voulez-vous analyser ?",
                    ["Mon troupeau (chiffres bruts)", "Une région (taux moyens)"], horizontal=True)
    c1, c2 = st.columns(2)
    region = c1.selectbox("Région", REGIONS, index=REGIONS.index("KOLDA"))
    espece = c2.selectbox("Espèce", core.ESPECES, index=2)

    if mode.startswith("Mon troupeau"):
        st.caption("Saisissez les chiffres des 12 derniers mois.")
        a, b, c = st.columns(3)
        effectif = a.number_input("Nombre total d'animaux", 1, 5000, 30)
        femelles = b.number_input("Dont femelles", 0, 5000, 18)
        naissances = c.number_input("Naissances vivantes", 0, 5000, 9)
        a, b, c = st.columns(3)
        ventes = a.number_input("Animaux vendus ou abattus", 0, 5000, 4)
        transh = b.number_input("Animaux partis en transhumance", 0, 5000, 0)
        achats = c.number_input("Animaux achetés", 0, 5000, 1)
        valeurs = core.taux_depuis_troupeau(effectif, femelles, naissances, ventes, transh, achats)
        if effectif > panel.taille_moy.max() * 2:
            st.warning("Ce troupeau est bien plus grand que les moyennes régionales utilisées "
                       "pour entraîner le modèle : la prédiction est moins fiable.")
    else:
        ref = panel[(panel["Région"] == region) & (panel.Espece == espece)].sort_values("Année")
        med_esp = panel[panel.Espece == espece].median(numeric_only=True)
        defaut = ref.iloc[-1].fillna(med_esp) if len(ref) else med_esp
        defaut = defaut.fillna(0)
        a, b, c = st.columns(3)
        valeurs = {
            "taille_moy": a.number_input("Taille moyenne du troupeau", 0.5, 500.0,
                                         float(round(defaut["taille_moy"], 1))),
            "tx_natalite": b.number_input("Taux de natalité (%)", 0.0, 300.0,
                                          float(round(defaut["tx_natalite"], 1))),
            "tx_exploitation": c.number_input("Taux d'exploitation (%)", 0.0, 300.0,
                                              float(round(defaut["tx_exploitation"], 1))),
        }
        a, b = st.columns(2)
        valeurs["part_transhumance"] = a.number_input("Part en transhumance (%)", 0.0, 100.0,
                                                      float(round(defaut["part_transhumance"], 1)))
        valeurs["tx_achat"] = b.number_input("Taux d'achat (%)", 0.0, 100.0,
                                             float(round(defaut["tx_achat"], 1)))
        st.caption("Valeurs pré-remplies avec la dernière année disponible pour cette région.")

    if st.button("Lancer la prédiction", type="primary"):
        p = core.predire(mod, colonnes, medianes, region, espece, valeurs)
        niv = core.niveau_alerte(p, espece, seuils)
        st.markdown(
            f"<div style='padding:1.2rem;border-radius:10px;background:{COULEURS[niv]};color:white'>"
            f"<h3 style='margin:0;color:white'>Mortalité prévue : {fmt(p, 1)} %</h3>"
            f"<p style='margin:.4rem 0 0 0;font-size:1.1rem'>Alerte {niv.upper()} – {MESSAGES[niv]}</p></div>",
            unsafe_allow_html=True)
        st.caption(f"Seuils pour les {espece.lower()} : orange au-delà de "
                   f"{fmt(seuils.loc[espece, 'orange'], 1)} %, rouge au-delà de "
                   f"{fmt(seuils.loc[espece, 'rouge'], 1)} % (médiane et 3e quartile 2020-2022).")
        if mode.startswith("Mon troupeau"):
            morts = p / 100 * effectif
            st.write(f"Soit environ **{fmt(morts, 1)} animal(aux)** à risque sur les 12 prochains "
                     f"mois, d'une valeur de **{fmt(morts * core.PRIX_DEFAUT[espece])} FCFA**.")

# ---------------------------------------------------------------- Simulateur
elif page == "Simulateur de pertes":
    st.title("Simulateur : les pertes qu'un ciblage par l'IA permettrait d'éviter")
    st.write("Les moyens de prévention (vaccination, soins) sont dirigés vers les régions et "
             "espèces signalées par le modèle en 2022, puis comparés à un ciblage au hasard "
             "du même nombre d'animaux.")
    a, b = st.columns([1, 2])
    reduction = a.slider("Efficacité de l'intervention (réduction des morts)", 5, 50, 20, 5) / 100
    with b.expander("Modifier les prix (FCFA par tête)"):
        prix = {e: st.number_input(e, 0, 2_000_000, core.PRIX_DEFAUT[e], 500)
                for e in ["Ovins", "Caprins", "Bovins"]}
    r = core.simuler(sim, reduction, prix)
    k1, k2, k3 = st.columns(3)
    k1.metric("Animaux sauvés grâce au ciblage IA", fmt(r["sauves_ia"]))
    k2.metric("Animaux sauvés en plus qu'au hasard", fmt(r["gain"]),
              f"+{fmt(100 * r['gain'] / r['sauves_hasard'])} %")
    k3.metric("Valeur des pertes évitées", f"{fmt(r['valeur_ia'] / 1e9, 2)} Mds FCFA")
    st.write(f"En ciblant **{fmt(100 * r['part_effectif_cible'])} %** du cheptel, les alertes "
             f"couvrent **{fmt(100 * r['part_morts_couverte'])} %** des morts.")
    comp = pd.DataFrame({"Animaux sauvés": [r["sauves_hasard"], r["sauves_ia"]]},
                        index=["Ciblage au hasard", "Ciblage par l'IA"])
    st.bar_chart(comp, color="#1565c0")
    t = r["par_espece"].rename(columns={"evites": "Animaux sauvés", "valeur": "Valeur (FCFA)"})
    st.dataframe(t.round(0), use_container_width=True)
    st.caption("Prix par défaut : IPAR (2023) pour les ovins et caprins, Sow et al. (2021) pour "
               "les bovins. Les résultats dépendent des hypothèses choisies.")

# ---------------------------------------------------------------- À propos
else:
    st.title("À propos de l'application")
    st.write(
        "ÉlevIA Sénégal est un démonstrateur de **gestion prédictive** réalisé dans le cadre "
        "d'un mémoire de fin d'études sur la contribution de l'intelligence artificielle à la "
        "performance technico-économique des exploitations d'élevage au Sénégal.")
    st.subheader("Données")
    st.write("- Enquête Agricole Annuelle (DAPSA) : flux et effectifs des animaux 2020-2024, "
             "coûts et revenus de l'élevage 2021.\n"
             "- Unité d'analyse : moyenne des exploitations familiales d'une région, pour une "
             "espèce et une année (98 observations en 2020-2022).")
    st.subheader("Modèle")
    st.write("Gradient boosting (300 arbres, profondeur 2), entraîné sur 2020-2022. Variables : "
             "taille du troupeau, transhumance, natalité, taux d'exploitation, achats, espèce, région.")
    c1, c2 = st.columns(2)
    p22 = perf22.rename(columns={"R2": "R²"}).round(2)
    c1.write("**Test sur 2022** (modèles entraînés sur 2020-2021)")
    c1.dataframe(p22, hide_index=True, use_container_width=True)
    p24 = perf24.rename(columns={"R2": "R²"}).round(2)
    c2.write("**Test sur 2024** (modèles entraînés sur 2020-2022)")
    c2.dataframe(p24, hide_index=True, use_container_width=True)
    st.subheader("Variables les plus déterminantes")
    im = imp.rename(index=core.LABELS)["importance"].sort_values() * 100
    st.bar_chart(im, horizontal=True, y_label="Importance relative (%)")
    st.subheader("Limites")
    st.write("Les prédictions décrivent des tendances moyennes et ne remplacent pas l'avis d'un "
             "vétérinaire. Le climat et la vaccination ne sont pas encore intégrés au modèle.")
