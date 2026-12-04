"""ÉlevIA Sénégal – application de gestion prédictive de la mortalité des ruminants.

Démonstrateur réalisé dans le cadre d'un mémoire de fin d'études.
Données : Enquête Agricole Annuelle (DAPSA), 2020-2024.
Lancement local : streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import core

st.set_page_config(page_title="ÉlevIA Sénégal", page_icon="🐄", layout="wide")

VERT, ORANGE, ROUGE, BLEU = "#2e7d32", "#ef6c00", "#c62828", "#1565c0"
COULEURS_ESPECES = {"Bovins": "#2E6F95", "Ovins": "#D9822B", "Caprins": "#4C9A2A"}

# Empêche la traduction automatique du navigateur (la page est déjà en français)
components.html(
    "<script>const d=window.parent.document;d.documentElement.lang='fr';"
    "d.documentElement.setAttribute('translate','no');"
    "d.documentElement.classList.add('notranslate');</script>", height=0)

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1200px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f3d2e 0%, #1b5e43 100%);}
[data-testid="stSidebar"] * {color: #f1f8f4 !important;}
.hero {background: linear-gradient(120deg, #1b5e43 0%, #2e7d32 55%, #7cb342 100%);
       border-radius: 16px; padding: 1.4rem 1.8rem; color: white; margin-bottom: 1.2rem;
       box-shadow: 0 6px 18px rgba(27,94,67,.25);}
.hero h1 {color: white; font-size: 1.9rem; margin: 0 0 .3rem 0;}
.hero p {color: #e8f5e9; font-size: 1.02rem; margin: 0;}
.carte {background: white; border: 1px solid #e3e8ee; border-radius: 14px; padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(16,24,40,.06); height: 100%;}
.carte .titre {color: #5b6b7c; font-size: .85rem; text-transform: uppercase; letter-spacing: .04em;}
.carte .valeur {color: #1f2d3d; font-size: 1.9rem; font-weight: 700; margin-top: .2rem;}
.carte .note {color: #7b8a9a; font-size: .8rem;}
.alerte {border-radius: 16px; padding: 1.3rem 1.6rem; color: white; margin: .8rem 0;
         box-shadow: 0 6px 18px rgba(0,0,0,.15);}
.alerte h2 {color: white; margin: 0; font-size: 1.7rem;}
.alerte p {color: white; margin: .4rem 0 0 0; font-size: 1.05rem;}
.section {font-size: 1.15rem; font-weight: 700; color: #1b5e43; margin: 1.4rem 0 .4rem 0;
          border-left: 5px solid #7cb342; padding-left: .6rem;}
div.stButton > button {background: #1b5e43; color: white; border-radius: 10px; border: 0;
                       padding: .6rem 1.4rem; font-weight: 600;}
div.stButton > button:hover {background: #2e7d32; color: white;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def donnees():
    return (core.charger_panel(), core.charger_2024(), core.charger_economie(),
            core.charger_simulation(), *core.charger_perf())


@st.cache_resource
def modele(panel):
    return core.charger_modele(panel)


panel, ind24, eco, sim, perf22, perf24, imp = donnees()
mod, seuils, info_modele = modele(panel)
REGIONS = sorted(panel["Région"].unique())
COULEURS = {"vert": VERT, "orange": ORANGE, "rouge": ROUGE}
ICONES = {"vert": "✅", "orange": "⚠️", "rouge": "🚨"}
MESSAGES = {
    "vert": "Mortalité estimée au plus égale à la médiane historique de l'espèce : suivi habituel.",
    "orange": "Mortalité estimée au-dessus de la médiane historique : renforcer le suivi sanitaire "
              "et vérifier la vaccination, avec les services vétérinaires.",
    "rouge": "Mortalité estimée au-dessus du 3e quartile historique : une action préventive est à "
             "envisager avec les services vétérinaires (vaccination, soins, alimentation).",
}


def fmt(n, dec=0):
    return f"{n:,.{dec}f}".replace(",", " ").replace(".", ",")


def hero(titre, sous_titre):
    st.markdown(f"<div class='hero'><h1>{titre}</h1><p>{sous_titre}</p></div>",
                unsafe_allow_html=True)


def section(texte):
    st.markdown(f"<div class='section'>{texte}</div>", unsafe_allow_html=True)


def cartes(items):
    cols = st.columns(len(items))
    for col, (titre, valeur, note) in zip(cols, items):
        col.markdown(f"<div class='carte'><div class='titre'>{titre}</div>"
                     f"<div class='valeur'>{valeur}</div><div class='note'>{note}</div></div>",
                     unsafe_allow_html=True)


def barres_h(s: pd.Series, couleur, titre_x, suffixe=" %", dec=1):
    df = s.reset_index()
    df.columns = ["libelle", "valeur"]
    df["texte"] = df["valeur"].map(lambda v: fmt(v, dec) + suffixe)
    base = alt.Chart(df).encode(
        y=alt.Y("libelle:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
        x=alt.X("valeur:Q", title=titre_x))
    barres = base.mark_bar(color=couleur, cornerRadiusEnd=4).encode(
        tooltip=[alt.Tooltip("libelle:N", title=""), alt.Tooltip("texte:N", title=titre_x)])
    textes = base.mark_text(align="left", dx=4, color="#37474f").encode(text="texte:N")
    st.altair_chart((barres + textes).properties(height=max(220, 28 * len(df))),
                    use_container_width=True)


with st.sidebar:
    st.markdown("## 🐄 ÉlevIA Sénégal")
    st.caption("Gestion prédictive des exploitations d'élevage de ruminants")
    page = st.radio("Navigation", ["📊 Tableau de bord", "🔮 Prédiction et alerte",
                                   "💰 Simulateur de pertes", "ℹ️ À propos"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("Données : Enquête Agricole Annuelle (DAPSA), 2020-2024.")
    st.caption("Démonstrateur académique : les résultats sont indicatifs.")

# ---------------------------------------------------------------- Tableau de bord
if page.endswith("Tableau de bord"):
    hero("Tableau de bord de l'élevage",
         "Performance moyenne des exploitations familiales d'élevage, par espèce, région et année.")
    c1, c2 = st.columns(2)
    espece = c1.selectbox("Espèce", core.ESPECES)
    annee = c2.selectbox("Année", [2022, 2021, 2020, 2024])

    if annee == 2024:
        d = ind24[ind24.Espece == espece].rename(columns={
            "tx_mortalite": "Mortalité (%)", "tx_natalite": "Natalité (%)",
            "tx_exploitation": "Exploitation (%)"})
        st.info("2024 : la DAPSA publie des moyennes par ménage éleveur ; certaines régions "
                "ne sont pas renseignées.")
    else:
        sel = panel[(panel.Espece == espece) & (panel.Année == annee)]
        d = core.indicateurs_ponderes(sel, ["Région"])
        nat = core.indicateurs_ponderes(sel, ["Espece"]).iloc[0]
        cartes([
            ("Mortalité", f"{fmt(nat['Mortalité (%)'], 1)} %", "des animaux morts dans l'année"),
            ("Natalité", f"{fmt(nat['Natalité (%)'], 1)} %", "naissances pour 100 femelles"),
            ("Exploitation", f"{fmt(nat['Exploitation (%)'], 1)} %", "vendus ou abattus"),
            ("Animaux morts", fmt(nat["morts"]), f"{espece.lower()} en {annee}"),
        ])

    section(f"Mortalité par région – {espece.lower()}, {annee}")
    d2 = d.dropna(subset=["Mortalité (%)"]).copy()
    d2["Région"] = d2["Région"].str.title()
    barres_h(d2.set_index("Région")["Mortalité (%)"], ROUGE, "Mortalité (%)")

    section("Évolution nationale de la mortalité")
    evol = core.indicateurs_ponderes(panel, ["Année", "Espece"])
    evol["Année"] = evol["Année"].astype(str)
    ligne = alt.Chart(evol).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
        x=alt.X("Année:N", title=None),
        y=alt.Y("Mortalité (%):Q", title="Mortalité (%)"),
        color=alt.Color("Espece:N", title="Espèce",
                        scale=alt.Scale(domain=list(COULEURS_ESPECES),
                                        range=list(COULEURS_ESPECES.values()))),
        tooltip=["Espece:N", "Année:N", alt.Tooltip("Mortalité (%):Q", format=".1f")])
    st.altair_chart(ligne.properties(height=300), use_container_width=True)

    with st.expander("Voir le tableau détaillé"):
        cols = [c for c in ["Région", "Mortalité (%)", "Natalité (%)", "Exploitation (%)",
                            "Transhumance (%)"] if c in d.columns]
        st.dataframe(d[cols].round(1), hide_index=True, use_container_width=True)

    section("Rentabilité de l'élevage par région (2021)")
    e = eco[(eco["type-de-producteur"] == "Tous les producteurs confondus")
            & (eco.region != "SENEGAL")].copy()
    e["region"] = e["region"].str.title()
    barres_h(e.set_index("region")["tx_marge"], VERT, "Taux de marge (%)", dec=0)
    st.caption("Source : EAA 2021, coûts et revenus agricoles (DAPSA). Le coût de la "
               "main-d'œuvre n'étant pas renseigné par région, les marges sont surestimées.")

# ---------------------------------------------------------------- Prédiction
elif page.endswith("Prédiction et alerte"):
    hero("Prédiction et alerte",
         "Estimez la mortalité attendue et le niveau de risque de votre exploitation, "
         "ou des exploitations d'une région, à partir des chiffres de l'année.")
    mode = st.radio("Que voulez-vous analyser ?",
                    ["🏡 Mon exploitation (chiffres de mon troupeau)", "🗺️ Exploitations d'une région (moyennes)"],
                    horizontal=True)
    c1, c2 = st.columns(2)
    region = c1.selectbox("Région", REGIONS, index=REGIONS.index("KOLDA"),
                          format_func=str.title)
    espece = c2.selectbox("Espèce", core.ESPECES, index=2)
    troupeau = "Mon exploitation" in mode

    imputees_region = []
    if troupeau:
        st.warning("**Mode exploratoire.** Le modèle a appris sur des moyennes d'exploitations par "
                   "région et par espèce. Il n'a pas été validé sur des exploitations individuelles : "
                   "le résultat est une indication, pas une mesure de la mortalité de votre troupeau.")
        st.caption("Chiffres de votre exploitation : effectif actuel, et événements des 12 derniers mois. "
                   "Cochez « inconnu » si vous ne connaissez pas une valeur : elle sera remplacée par la "
                   "médiane des données d'apprentissage, et signalée.")

        def saisie(col, label, defaut, inconnu_possible=True):
            v = col.number_input(label, 0, 100000, defaut)
            if inconnu_possible and col.checkbox("inconnu", key="inc_" + label):
                return None
            return v

        a, b, c = st.columns(3)
        effectif = a.number_input("Nombre total d'animaux (obligatoire)", 0, 100000, 30)
        femelles = saisie(b, "Dont femelles", 18)
        naissances = saisie(c, "Naissances vivantes (12 mois)", 9)
        a, b, c = st.columns(3)
        ventes = saisie(a, "Vendus ou abattus (12 mois)", 4)
        transh = saisie(b, "Partis en transhumance", 0)
        achats = saisie(c, "Achetés (12 mois)", 1)
        erreurs, avertissements = core.valider_troupeau(effectif, femelles, naissances, ventes, transh, achats)
        for e in erreurs:
            st.error(e)
        for w in avertissements:
            st.warning(w)
        valeurs = (core.taux_depuis_troupeau(effectif, femelles, naissances, ventes, transh, achats)
                   if not erreurs else None)
        if effectif > panel.taille_moy.max() * 2:
            st.warning("Ce troupeau est bien plus grand que les moyennes utilisées pour entraîner le "
                       "modèle : l'estimation est encore moins fiable.")
    else:
        ref = panel[(panel["Région"] == region) & (panel.Espece == espece)].sort_values("Année")
        med_esp = panel[panel.Espece == espece].median(numeric_only=True)
        derniere = ref.iloc[-1] if len(ref) else pd.Series(dtype=float)
        defaut, imputees_region = {}, []
        for f in core.FEATS:
            if f in derniere and pd.notna(derniere[f]):
                defaut[f] = float(derniere[f])
            else:
                defaut[f] = float(med_esp[f]); imputees_region.append(core.LABELS[f])
        a, b, c = st.columns(3)
        valeurs = {
            "taille_moy": a.number_input("Taille moyenne du troupeau (têtes)", 0.5, 500.0,
                                         round(defaut["taille_moy"], 1)),
            "tx_natalite": b.number_input("Taux de natalité (%)", 0.0, 300.0, round(defaut["tx_natalite"], 1)),
            "tx_exploitation": c.number_input("Taux d'exploitation (%)", 0.0, 300.0,
                                              round(defaut["tx_exploitation"], 1)),
        }
        a, b = st.columns(2)
        valeurs["part_transhumance"] = a.number_input("Part en transhumance (%)", 0.0, 100.0,
                                                      round(defaut["part_transhumance"], 1))
        valeurs["tx_achat"] = b.number_input("Taux d'achat (%)", 0.0, 100.0, round(defaut["tx_achat"], 1))
        annee = int(derniere["Année"]) if len(ref) else None
        st.caption(f"Valeurs pré-remplies avec les moyennes des exploitations de la région en {annee} (EAA)."
                   if annee else "Pas de données pour cette région et cette espèce : valeurs pré-remplies "
                                 "avec la médiane nationale de l'espèce.")
        if imputees_region and annee:
            st.info("Non publiées pour cette région, complétées par la médiane de l'espèce : "
                    + ", ".join(imputees_region) + ".")

    if st.button("Lancer la prédiction", disabled=valeurs is None):
        p, imputees = core.predire(mod, region, espece, valeurs)
        section("Valeurs réellement utilisées")
        utilisees = pd.DataFrame({
            "Variable": [core.LABELS[f] for f in core.FEATS],
            "Valeur": [fmt(imputees.get(f, valeurs[f]), 1) for f in core.FEATS],
            "Origine": ["imputée (médiane d'apprentissage)" if f in imputees else "saisie"
                        for f in core.FEATS],
        })
        st.dataframe(utilisees, hide_index=True, use_container_width=True)
        niv = core.niveau_alerte(p, espece, seuils)
        st.markdown(
            f"<div class='alerte' style='background:{COULEURS[niv]}'>"
            f"<h2>{ICONES[niv]} Mortalité estimée par le modèle : {fmt(p, 1)} %</h2>"
            f"<p><b>Alerte {niv.upper()}</b> – {MESSAGES[niv]}</p></div>",
            unsafe_allow_html=True)
        o, r = seuils.loc[espece, "orange"], seuils.loc[espece, "rouge"]
        echelle = pd.DataFrame({"debut": [0, o, r], "fin": [o, r, max(r * 1.8, p * 1.1)],
                                "zone": ["≤ médiane", "> médiane", "> 3e quartile"]})
        jauge = alt.Chart(echelle).mark_bar(height=26).encode(
            x=alt.X("debut:Q", title="Mortalité (%)"), x2="fin:Q",
            color=alt.Color("zone:N", legend=None,
                            scale=alt.Scale(domain=["≤ médiane", "> médiane", "> 3e quartile"],
                                            range=[VERT, ORANGE, ROUGE])))
        repere = alt.Chart(pd.DataFrame({"p": [p]})).mark_rule(
            color="#1f2d3d", strokeWidth=4).encode(x="p:Q")
        st.altair_chart((jauge + repere).properties(height=70), use_container_width=True)
        st.caption(f"Seuils statistiques pour les {espece.lower()} : orange au-delà de {fmt(o, 1)} %, "
                   f"rouge au-delà de {fmt(r, 1)} % (médiane et 3e quartile des moyennes régionales "
                   f"2020-2022). Ce ne sont pas des normes vétérinaires officielles. Une alerte ne "
                   f"remplace pas un diagnostic vétérinaire.")
        if troupeau:
            morts = p / 100 * effectif
            cartes([
                ("Animaux exposés (estimation)", fmt(morts, 1), "mortalité estimée × effectif"),
                ("Valeur exposée (estimation)", f"{fmt(morts * core.PRIX_DEFAUT[espece])} FCFA",
                 "× prix moyen par tête"),
            ])
            st.caption("Estimation, pas un nombre d'animaux qui mourront avec certitude. Prix par tête : "
                       "ovin 74 500 et caprin 47 500 FCFA (IPAR, 2023), bovin 185 500 FCFA (Sow et al., 2021).")
            section("Fiche de votre exploitation")
            ref = panel[(panel["Région"] == region) & (panel.Espece == espece)].sort_values("Année")
            moy = ref.iloc[-1] if len(ref) else panel[panel.Espece == espece].median(numeric_only=True)
            lignes = [("Taille du troupeau (têtes)", "taille_moy"), ("Natalité (%)", "tx_natalite"),
                      ("Taux d'exploitation (%)", "tx_exploitation"),
                      ("Part en transhumance (%)", "part_transhumance"), ("Taux d'achat (%)", "tx_achat")]
            fiche = pd.DataFrame({
                "Indicateur": [l for l, _ in lignes] + ["Mortalité (%)"],
                "Votre exploitation": [("–" if pd.isna(valeurs[c]) else fmt(valeurs[c], 1)) for _, c in lignes] + [f"{fmt(p, 1)} (prévue)"],
                "Moyenne des exploitations de la région": [("–" if pd.isna(moy[c]) else fmt(moy[c], 1)) for _, c in lignes]
                + [f"{fmt(moy['tx_mortalite'], 1)} (observée)"],
            })
            st.dataframe(fiche, hide_index=True, use_container_width=True)
            st.caption(f"Comparaison avec la moyenne des exploitations de {region.title()} "
                       f"pour les {espece.lower()}, dernière année disponible de l'EAA." if len(ref) else
                       f"Pas de données pour les {espece.lower()} de {region.title()} : comparaison "
                       f"avec la médiane nationale des exploitations pour cette espèce.")

# ---------------------------------------------------------------- Simulateur
elif page.endswith("Simulateur de pertes"):
    hero("Simulateur de pertes évitables",
         "Et si la vaccination et les soins étaient dirigés là où le modèle donne l'alerte ?")
    a, b = st.columns([1, 2])
    reduction = a.slider("Efficacité de l'intervention (% de morts en moins)",
                         5, 50, 20, 5) / 100
    with b.expander("Modifier les prix (FCFA par tête)"):
        prix = {e: st.number_input(e, 0, 2_000_000, core.PRIX_DEFAUT[e], 500)
                for e in ["Ovins", "Caprins", "Bovins"]}
    r = core.simuler(sim, reduction, prix)
    cartes([
        ("Animaux sauvés (ciblage IA)", fmt(r["sauves_ia"]), "base : année 2022"),
        ("Gain par rapport au hasard", f"+{fmt(r['gain'])}",
         f"soit +{fmt(100 * r['gain'] / r['sauves_hasard'])} % d'animaux sauvés"),
        ("Valeur théorique des pertes évitées", f"{fmt(r['valeur_ia'] / 1e9, 2)} Mds",
         "FCFA, selon le scénario choisi"),
    ])
    st.markdown(f"En ciblant **{fmt(100 * r['part_effectif_cible'])} %** du cheptel, "
                f"les alertes couvrent **{fmt(100 * r['part_morts_couverte'])} %** des morts.")
    section("Animaux sauvés selon la stratégie")
    comp = pd.Series({"Ciblage au hasard": r["sauves_hasard"],
                      "Ciblage par l'IA": r["sauves_ia"]})
    barres_h(comp, BLEU, "Animaux sauvés", suffixe="", dec=0)
    section("Détail par espèce")
    t = r["par_espece"].rename(columns={"evites": "Animaux sauvés", "valeur": "Valeur (FCFA)"})
    st.dataframe(t.apply(lambda col: col.map(fmt)), use_container_width=True)
    st.caption("Scénario théorique, pas un impact observé : les coûts de l'intervention ne sont pas "
               "déduits, et seul un pilote sur le terrain permettrait de mesurer les animaux réellement "
               "sauvés. Le ciblage au hasard est calculé en espérance, sur la même part du cheptel, avec "
               "la même réduction. Prix par défaut : IPAR (2023) pour les ovins et caprins, Sow et al. "
               "(2021) pour les bovins.")

# ---------------------------------------------------------------- À propos
else:
    hero("À propos d'ÉlevIA Sénégal",
         "Un démonstrateur de gestion prédictive issu d'un mémoire de fin d'études.")
    st.write("ÉlevIA transforme les statistiques que l'État collecte déjà en **alertes précoces**, "
             "pour cibler la prévention là où les animaux risquent le plus de mourir.")
    st.write("Le modèle est entraîné sur l'Enquête agricole annuelle, dont l'unité d'enquête est "
             "l'**exploitation familiale d'élevage** (le ménage éleveur). Il peut être utilisé de deux "
             "façons : pour **une exploitation**, à partir des chiffres de son troupeau, ou pour "
             "**l'ensemble des exploitations d'une région**, à partir de leurs moyennes.")
    cartes([
        ("Données", "EAA 2020-2024", "DAPSA, flux et effectifs des animaux"),
        ("Observations", "98", "moyennes des exploitations par région, espèce et année"),
        ("Modèle", "Gradient boosting", "300 arbres, profondeur 2"),
    ])
    section("Précision du modèle")
    c1, c2 = st.columns(2)
    c1.write("**Test sur 2022** (modèles entraînés sur 2020-2021)")
    c1.dataframe(perf22.rename(columns={"R2": "R²"}).round(2), hide_index=True,
                 use_container_width=True)
    c2.write("**Test sur 2024** (modèles entraînés sur 2020-2022)")
    c2.dataframe(perf24.rename(columns={"R2": "R²"}).round(2), hide_index=True,
                 use_container_width=True)
    section("Variables les plus déterminantes")
    im = imp.rename(index=core.LABELS)["importance"] * 100
    barres_h(im, BLEU, "Importance relative (%)", dec=0)
    section("Limites")
    st.write("Les prédictions décrivent des tendances moyennes et ne remplacent pas l'avis d'un "
             "vétérinaire. Le climat et la vaccination ne sont pas encore intégrés au modèle.")
    st.write("Le modèle estime la mortalité **attendue compte tenu des chiffres de l'année** "
             "(diagnostic du risque). Pour anticiper l'année suivante, il doit être lu avec la "
             "mortalité observée l'année précédente : avec les données disponibles, cette dernière "
             "reste le meilleur indicateur du risque à un an.")
    st.write(f"Modèle : {info_modele.get('origine', 'chargé depuis models/modele.joblib')}"
             f"{', entraîné le ' + info_modele['date_entrainement'][:10] if 'date_entrainement' in info_modele else ''}"
             f", scikit-learn {info_modele.get('sklearn')}, 98 observations 2020-2022.")
    st.write("Données personnelles : l'application ne demande ni nom ni localisation précise, "
             "et n'enregistre pas les chiffres saisis, qui restent dans la session du navigateur. "
             "L'hébergeur (Render) conserve des journaux techniques de connexion, sans le contenu "
             "des saisies.")
    st.write("Règle d'alerte : orange au-delà de la médiane de l'espèce sur 2020-2022, rouge "
             "au-delà du troisième quartile. C'est la même règle que celle utilisée pour évaluer "
             "le modèle dans le mémoire.")
