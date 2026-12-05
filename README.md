# CNN pour classer les expressions du visage (FER-2013)

Projet universitaire : classification de 7 expressions faciales avec un CNN
(TensorFlow/Keras), puis démonstration en temps réel via webcam.

**État : phase 1 (fondations).** Entraînement, évaluation, webcam et Streamlit
ne sont pas encore développés.

## Installation (Windows 11, PowerShell, Python 3.12)

```powershell
cd facial-expression-cnn
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell refuse d'activer l'environnement (politique d'exécution) :

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Dans VS Code : `Ctrl+Shift+P` → *Python: Select Interpreter* → choisir `.venv`.

## Télécharger FER-2013

1. Créer un compte gratuit sur <https://www.kaggle.com> et ouvrir la page du dataset
   « FER-2013 » (recherche Kaggle : `fer2013`, version organisée en dossiers
   `train/` et `test/` contenant un sous-dossier par émotion).
2. Cliquer sur **Download** : on obtient une archive `.zip`.
3. Extraire l'archive pour obtenir exactement :

```
data/fer2013/
├── train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
└── test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

Exemple PowerShell (si l'archive est dans Téléchargements ; adapter le nom du `.zip`) :

```powershell
Expand-Archive -Path "$HOME\Downloads\archive.zip" -DestinationPath "data\fer2013"
```

Si l'extraction crée un dossier intermédiaire (`data\fer2013\archive\train`),
déplacer `train` et `test` directement sous `data\fer2013\`.

Alternative en ligne de commande (nécessite un jeton API Kaggle) :
`pip install kaggle`, puis `kaggle datasets download -d <identifiant-du-dataset>`.

## Commandes

```powershell
python check_dataset.py                      # rapport sur le dataset
python check_dataset.py --check-duplicates   # + recherche d'images identiques
python -m pytest                             # tests
python -m fer.model                          # résumé du modèle CNN
```

## Rôle des fichiers

| Fichier | Rôle |
|---|---|
| `fer/config.py` | Constantes uniques : chemins, taille d'image, classes (ordre fixe), hyperparamètres |
| `fer/dataset_check.py` | Vérification du dataset (sans TensorFlow) et listage des images |
| `fer/dataset.py` | Chargement `tf.data`, séparation train/validation stratifiée, jeu de test indépendant |
| `fer/preprocessing.py` | Décodage, niveaux de gris, 48×48, normalisation [0, 1], one-hot |
| `fer/model.py` | Architecture CNN et compilation (Adam, entropie croisée catégorielle) |
| `check_dataset.py` | Commande qui affiche le rapport de `dataset_check` |
| `tests/test_project.py` | Tests (données synthétiques) |
| `pytest.ini` | Rend `import fer` possible depuis pytest |
| `requirements.txt` | Versions exactes des dépendances |

## Règles à respecter

- `test/` ne sert **jamais** à entraîner ni à régler le modèle : seulement à l'évaluation finale.
- L'ordre des classes est défini dans `config.CLASS_NAMES` et nulle part ailleurs.
- Les tests utilisent des images **synthétiques** générées dans un dossier temporaire ; elles ne sont pas FER-2013.
