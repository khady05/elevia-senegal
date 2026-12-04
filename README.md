# ÉlevIA Sénégal

Démonstrateur de **gestion prédictive de la mortalité des ruminants** au Sénégal, réalisé dans le cadre d'un mémoire de fin d'études.

L'application compte quatre pages :

1. **Tableau de bord** : mortalité, natalité, taux d'exploitation et rentabilité par région, espèce et année.
2. **Prédiction et alerte** : mortalité estimée et niveau d'alerte statistique (vert, orange, rouge). Le mode « Exploitations d'une région » est le mode validé ; le mode « Mon exploitation » est exploratoire (modèle appris sur des moyennes régionales).
3. **Simulateur de pertes** : valeur théorique des pertes évitées selon un scénario, ciblage par l'IA comparé à un ciblage au hasard de même couverture.
4. **À propos** : données, modèle, performances et limites.

Données : Enquête Agricole Annuelle (DAPSA), 2020-2024. Modèle : gradient boosting (scikit-learn).

## Mettre l'application en ligne (gratuit)

### Étape 1 : déposer le code sur GitHub

1. Créez un compte sur https://github.com, puis cliquez sur **New repository**.
2. Nommez-le `elevia-senegal`, laissez-le **Public**, puis cliquez sur **Create repository**.
3. Sur la page du dépôt, cliquez sur **uploading an existing file**.
4. Glissez-déposez **tout le contenu** du dossier décompressé : `app.py`, `core.py`, `requirements.txt`, `render.yaml`, `README.md`, et les dossiers `data` et `.streamlit`.
   - Le dossier `.streamlit` est caché sur certains ordinateurs. S'il n'est pas envoyé, ce n'est pas grave : l'application fonctionne sans lui.
5. Cliquez sur **Commit changes**.

### Étape 2 : déployer sur Render

1. Créez un compte sur https://render.com, avec l'option **Sign in with GitHub**.
2. Cliquez sur **New +**, puis **Blueprint**, et choisissez le dépôt `elevia-senegal`. Render lit le fichier `render.yaml` et configure tout seul le service.
3. Cliquez sur **Apply** et attendez la fin de l'installation (5 à 10 minutes la première fois).
4. L'adresse de l'application s'affiche en haut de la page, sous la forme `https://elevia-senegal.onrender.com`.

**Si l'option Blueprint pose problème**, choisissez **New +**, puis **Web Service**, sélectionnez le dépôt et remplissez :

- Runtime : `Python 3`
- Build Command : `pip install -r requirements.txt`
- Start Command : `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- Instance Type : `Free`
- Dans **Environment**, ajoutez la variable `PYTHON_VERSION` avec la valeur `3.11.9`.

### Bon à savoir

- Avec l'offre gratuite, l'application se met en veille après 15 minutes sans visite. Le premier chargement prend alors environ une minute. **Ouvrez-la quelques minutes avant votre soutenance.**
- Pour modifier l'application, changez les fichiers sur GitHub : Render redéploie automatiquement.

## Lancer l'application sur son ordinateur

```
pip install -r requirements.txt
python train.py          # entraîne le modèle et crée models/modele.joblib + models/metadata.json
streamlit run app.py
```

Si `models/` est absent, l'application entraîne le modèle au démarrage (même résultat).

## Structure du projet

```
app.py                 interface Streamlit (4 pages)
core.py                données, Pipeline scikit-learn, prédiction, seuils, contrôles de saisie, simulation
train.py               entraînement et sauvegarde du modèle (joblib) avec sa fiche de traçabilité
tests/test_core.py     tests automatiques (pytest)
data/                  données préparées à partir de l'EAA (DAPSA)
models/                modèle entraîné (créé par train.py, non versionné)
requirements.txt       versions figées des bibliothèques
render.yaml            déploiement sur Render (exécute train.py à la construction)
```

## Tests

```
pip install -r requirements-dev.txt
python -m pytest -q
```

Les tests vérifient les formules, les contrôles de saisie, l'absence de fuite dans l'imputation, la règle stricte des seuils, la simulation (y compris la reproduction des chiffres du mémoire) et le comportement en cas de prix ou de fichier manquant.

## Mettre à jour les données

Remplacer les fichiers de `data/` en gardant les mêmes colonnes, relancer `python train.py` puis `python -m pytest -q`. Sur Render, un nouveau dépôt sur GitHub relance automatiquement l'entraînement.

## Données personnelles

L'application ne demande ni nom ni localisation précise et n'enregistre pas les chiffres saisis (ils restent dans la session du navigateur). L'hébergeur conserve des journaux techniques de connexion, sans le contenu des saisies.

Puis ouvrez http://localhost:8501 dans le navigateur.
