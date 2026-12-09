# Arborescence du projet — Détection d'émotions dans la poésie arabe

Ce document décrit **chaque dossier** du projet, **les fichiers qu'il doit contenir**, et pour chaque
fichier de code **ce que fait son contenu**. Le projet suit la méthode **CRISP-DM** :
collecte → compréhension → préparation → feature engineering → modélisation → évaluation → déploiement.

Tâche : classer un poème arabe dans une des 3 émotions **Joy (فرح) / Sadness (حزن) / Love (حب)**,
sur le jeu de données de Shahriar et al. (2023), 9 452 poèmes.

---

## 1. Vue d'ensemble

```
arabic-poem-emotion/
├── README.md                     ← présentation, comment exécuter, résultats
├── ARBORESCENCE.md               ← ce document
├── Rapport_Phase1_Detection_Emotions_Arabe.pdf   ← rapport de la phase 1 (business understanding)
├── requirements.txt              ← dépendances complètes (notebooks + app + tests)
├── requirements-app.txt          ← dépendances minimales pour prédire (app / Docker)
├── pytest.ini                    ← configuration des tests
├── Dockerfile, .dockerignore     ← image Docker de l'application
├── .gitignore                    ← fichiers à ne pas versionner (caches)
│
├── data/                         ← toutes les données, de la plus brute à la plus préparée
│   ├── raw/                      ← fichiers source, jamais modifiés
│   ├── external/                 ← sources complémentaires (lexique d'émotions)
│   ├── interim/                  ← étape intermédiaire (fichier réparé)
│   └── processed/                ← données prêtes pour la modélisation
│       └── features/             ← vectoriseurs et matrices du notebook 04
│
├── notebooks/                    ← une étape CRISP-DM par notebook (01 → 07)
├── src/                          ← code Python réutilisable (importé par notebooks, app, tests)
├── models/                       ← modèle final entraîné + sa fiche descriptive
├── reports/                      ← tableaux de résultats (.csv/.json) et figures (.png)
│   └── figures/<notebook>/       ← un sous-dossier de figures par notebook
├── app/                          ← application web Streamlit
└── tests/                        ← tests automatiques (pytest)
```

**Règle d'organisation :** les notebooks restent « minces » (ils racontent et affichent) ; tout le code
réutilisé ailleurs est dans `src/`. Les données ne circulent que dans un sens :
`raw → interim → processed → features → models`.

---

## 2. Fichiers à la racine

| Fichier | Rôle |
|---|---|
| `README.md` | Présentation du projet, structure, commandes pour exécuter les notebooks, l'application et les tests, tableau des résultats clés. |
| `ARBORESCENCE.md` | Ce document. |
| `Rapport_Phase1_Detection_Emotions_Arabe.pdf` | Rapport de la phase 1 (compréhension du métier, objectifs, plan). |
| `requirements.txt` | Toutes les bibliothèques Python nécessaires : pandas, numpy, scipy, scikit-learn, matplotlib, nltk (stemmer ISRI), Arabic-Stopwords, PyArabic, arabic-reshaper + python-bidi (affichage de l'arabe dans les graphiques), wordcloud, joblib, jupyter, streamlit, pytest. |
| `requirements-app.txt` | Sous-ensemble minimal pour **utiliser** le modèle (sans notebooks ni graphiques). `scikit-learn==1.8.0` est figé car le modèle sauvegardé doit être rechargé avec la même version. |
| `pytest.ini` | Dit à pytest de chercher les tests dans `tests/` et d'ajouter la racine au `PYTHONPATH` (pour que `import src...` fonctionne). |
| `Dockerfile` | Construit une image Python 3.13 qui installe `requirements-app.txt`, copie uniquement `src/`, `app/`, le modèle et le lexique, puis lance Streamlit sur le port 8501. |
| `.dockerignore` | Exclut de l'image les données volumineuses, notebooks, rapports et caches. |
| `.gitignore` | Exclut de Git les caches Python/Jupyter/pytest et le fichier de test « smoke » du notebook 07. |

---

## 3. `data/` — les données

### 3.1 `data/raw/` — données brutes (ne jamais modifier)

| Fichier | Contenu |
|---|---|
| `Arabic Poems dataset.csv` | Le fichier original téléchargé depuis GitHub (19,8 Mo) : colonnes `poem_id`, `poem`, `verses`, `emotion` (joy / sad / love). |
| `README_source.md` | Documentation d'origine du dépôt des auteurs. |
| `collection_log.json` | Traçabilité : URL, commit GitHub, date de collecte, taille et empreinte SHA-256 du fichier (prouve qu'il n'a pas été modifié). |
| `data_dictionary.csv` | Dictionnaire des données : type et description de chaque colonne brute. |

### 3.2 `data/external/` — sources complémentaires

| Fichier | Contenu |
|---|---|
| `arabic_emotion_lexicon_seed.csv` | Petit lexique (115 mots) associant des mots arabes à une émotion (ex. فرح → Joy). Utilisé pour les features lexicales et la baseline « règle du lexique ». |
| `lexicon_features_by_poem.csv` | Nombre de mots du lexique par émotion pour chaque poème (`lex_joy`, `lex_sadness`, `lex_love`), produit par le notebook 03. |

### 3.3 `data/interim/` — étape intermédiaire

| Fichier | Contenu |
|---|---|
| `poems_repaired.csv` | Les 9 452 poèmes après réparation : 3 poèmes coupés sur 2 lignes recollés au niveau des octets, 3 étiquettes manquantes imputées (colonnes `label_imputed`, `record_repaired`). Contient le **texte brut** `poem`, utilisé par les notebooks 04–06 et les tests. |

### 3.4 `data/processed/` — données prêtes pour la modélisation (notebook 03)

| Fichier | Contenu |
|---|---|
| `poems_prepared.csv` | **Table principale** : 9 427 poèmes (doublons retirés) avec la colonne `split` (train/val/test), 4 versions du texte (`text_clean`, `text_nostop`, `text_stem`, `text_bert`) et les features dérivées (longueur, lexique, `length_bucket`, nombre de morceaux de 200 mots…). |
| `train.csv`, `val.csv`, `test.csv` | Les mêmes données découpées (70 / 15 / 15 %, stratifié) : 6 599 / 1 414 / 1 414 poèmes. |
| `tfidf_X_{train,val,test}.npz` | Matrices TF-IDF (mots 1–2-grammes, 56 002 colonnes) au format sparse. |
| `tfidf_vectorizer.joblib` | Le vectoriseur TF-IDF du notebook 03 (ajusté sur train). |
| `y_{train,val,test}.npy` | Étiquettes numériques (Joy = 0, Sadness = 1, Love = 2) dans le même ordre que les matrices. |
| `label_map.json` | Correspondance émotion ↔ numéro. |
| `class_weights.json` | Poids des classes « balanced » (Joy 1,62 ; Sadness 0,78 ; Love 0,92) pour compenser le déséquilibre. |
| `train_oversampled_ids.csv` | Identifiants de poèmes pour un sur-échantillonnage du train (option testée en préparation). |
| `preparation_log.json` | Journal de toutes les décisions du notebook 03 (lignes supprimées, vocabulaire par étape, split, paramètres TF-IDF…). |

### 3.5 `data/processed/features/` — représentations du notebook 04

| Fichier | Contenu |
|---|---|
| `word_vectorizer.joblib` | TF-IDF sur les **mots** (1–2-grammes, sur `text_nostop`), ajusté sur train. Identique à celui du notebook 03, mais réenregistré avec la version de scikit-learn installée. |
| `word_X_{train,val,test}.npz` | Matrices correspondantes (56 002 colonnes). |
| `char_vectorizer.joblib` | TF-IDF sur les **caractères** (`char_wb`, 2–5-grammes, max 200 000, sur `text_clean`), ajusté sur train. |
| `char_X_{train,val,test}.npz` | Matrices correspondantes (174 859 colonnes). `char_X_train.npz` pèse 66 Mo. |
| `engineered_scaler.joblib` | Standardisation (moyenne 0, écart-type 1) des 21 features « fabriquées », ajustée sur train. |
| `stylistic_{train,val,test}.csv` | Features stylistiques par poème (négation, vocatif, souhait, pronoms, `!`, `؟` pour 100 mots). |
| `representation.json` | La représentation retenue (mots + caractères), ses paramètres et tous les scores de validation. |

---

## 4. `notebooks/` — une étape CRISP-DM par notebook

À exécuter **dans l'ordre** : chaque notebook lit les sorties du précédent.

| Notebook | Étape | Ce qu'il fait | Ce qu'il produit |
|---|---|---|---|
| `01_data_collection.ipynb` | Collecte | Documente la source (dépôt GitHub, article), télécharge le CSV sans le modifier, calcule son empreinte SHA-256, inspecte les octets bruts, écrit le dictionnaire des données. | `data/raw/*`, `figures/01_collection/` |
| `02_data_understanding.ipynb` | Compréhension | Décrit les données (distribution des émotions, longueur des poèmes, diacritiques, vocabulaire, mots caractéristiques, loi de Zipf) et contrôle la qualité (encodage cassé, valeurs manquantes, doublons, valeurs extrêmes, variantes orthographiques, fiabilité des étiquettes). | `reports/data_*.csv`, `length_stats_by_emotion.csv`, `characteristic_words_per_emotion.csv`, `label_review_sample_50.csv`, 12 figures |
| `03_data_preparation.ipynb` | Préparation | Répare les 3 enregistrements cassés, supprime 25 doublons, normalise l'arabe, retire les mots vides avec précaution, applique le stemming, découpe train/val/test, calcule le TF-IDF, les poids de classes, les features lexicales et de longueur. | `data/interim/`, `data/processed/`, 9 figures |
| `04_feature_engineering.ipynb` | Feature engineering | Compare avec **le même modèle sonde** (LinearSVC C = 0,1) sur validation : TF-IDF mots, caractères, mots + caractères ; sélection χ² (1k, 10k, 50k, tout) ; features fabriquées seules et ajoutées. **Conclusion : mots + caractères, sans sélection.** | `data/processed/features/`, `reports/feature_comparison_val.csv`, 3 figures |
| `05_modeling.ipynb` | Modélisation | Baselines (classe majoritaire, règle du lexique), 3 modèles (ComplementNB, LogisticRegression, LinearSVC), réglage de C par validation croisée à 5 plis sur train, pipeline final calibré réentraîné sur train + val. | `models/`, `reports/model_comparison_val.csv`, `grid_search_cv_results.csv`, 2 figures |
| `06_evaluation.ipynb` | Évaluation | **Seule utilisation du test** : accuracy, macro-F1, rapport par classe, matrice de confusion, performance selon la longueur, erreurs les plus confiantes, explications globales (n-grammes les plus pondérés) et locales (contribution de chaque mot). | `reports/metrics_test.json`, `test_predictions.csv`, `top_features_per_emotion.csv`, 6 figures |
| `07_arabert_colab.ipynb` | Optionnel | Fine-tuning d'**AraBERT** sur GPU (Google Colab) : poèmes découpés en morceaux de 200 mots, moyenne des logits des morceaux par poème, choix de l'époque sur validation. Non exécuté en local (mode `SMOKE=1` pour un test rapide sur CPU). | `models/transformer_test_predictions.csv` |

---

## 5. `src/` — le code réutilisable

`src/` est un package Python (`__init__.py`, vide, le déclare comme tel). Les notebooks, l'application et
les tests importent ces modules : `from src import config, features, ...`.

### `src/config.py` — configuration centrale
- **Chemins** de tous les dossiers (`DATA_RAW`, `DATA_PROCESSED`, `DATA_FEATURES`, `MODELS`, `FIG_*` pour chaque notebook…), calculés à partir de la racine du projet ; les dossiers sont créés automatiquement s'ils n'existent pas.
- **Source** des données : URL du dépôt et du fichier brut, DOI de l'article.
- **Étiquettes** : `RAW_TO_EMOTION` (joy → Joy…), `LABEL_MAP` (Joy = 0, Sadness = 1, Love = 2), `EMOTIONS` (ordre fixe utilisé partout).
- **Couleurs** de chaque émotion pour tous les graphiques, et `RANDOM_STATE = 42` pour la reproductibilité.

### `src/arabic_text.py` — traitement du texte arabe
- **Diagnostic** : `text_profile(text)` compte caractères, mots, diacritiques (tashkeel), tatweel, variantes d'alef, caractères latins, chiffres, ponctuation, URL, caractères invalides…
- **Nettoyage**, une petite fonction par étape : `remove_tashkeel` (retire les diacritiques), `remove_tatweel` (ـ), `normalize_alef` (أ إ آ ٱ → ا), `normalize_yaa` (ى → ي), `normalize_taa` (ة → ه, optionnel), `remove_urls`, `remove_non_arabic`, `reduce_repeated` (ياااه → ياه), `squeeze_spaces`.
- `normalize(text)` enchaîne toutes ces étapes → produit `text_clean`. `light_normalize(text)` fait un nettoyage minimal pour AraBERT → `text_bert`.
- **Mots vides** : `arabic_stopwords()` charge la liste du package Arabic-Stopwords **en gardant** les mots porteurs d'émotion (`EMOTIONAL_FUNCTION_WORDS` : négation لا لم لن, vocatif يا, souhait ليت لعل, interjections آه, pronoms) ; `remove_stopwords` → `text_nostop`.
- **Racinisation** : `stem_text` utilise le stemmer ISRI de NLTK → `text_stem`. `light_stem_candidates(w)` enlève un préfixe/suffixe (ال، و، ـها…) pour retrouver un mot dans le lexique.
- **Textes longs** : `chunk_words(text, 200, 150)` découpe un poème en fenêtres de 200 mots qui se chevauchent (pour BERT, limité à 512 tokens).

### `src/viz.py` — graphiques
- `setup_style()` : style commun à toutes les figures (couleurs, grille, police DejaVu Sans qui contient l'arabe).
- `ar(text)` : affiche correctement l'arabe dans matplotlib (liaison des lettres + écriture de droite à gauche).
- `color(emotion)` / `palette()` : couleur de chaque émotion. `save(fig, dossier, nom)` : enregistre une figure en PNG dans `reports/figures/<notebook>/`.

### `src/features.py` — préparation d'un poème brut (notebook 04, déploiement)
- `prepare_text(raw_poem, verses=None)` : à partir d'un **poème brut**, recalcule **exactement** les colonnes du notebook 03 : les 4 versions du texte, nombre de mots / caractères / vers, mots par vers, longueur moyenne des mots, richesse du vocabulaire (type-token ratio), taux de diacritiques, comptes et densités du lexique, émotion dominante du lexique, tranche de longueur (court ≤ 50 mots, moyen ≤ 162, long), nombre de morceaux de 200 mots. Lève une erreur `ValueError` si le texte est vide ou ne contient aucun mot arabe. C'est la fonction appelée par l'application.
- `lexicon_map()` / `lexicon_counts(text)` : chargent le lexique et comptent les mots de chaque émotion.
- `stylistic_features(raw, text_clean)` : nouvelles features pour 100 mots : négation (لا لم لن ليس), vocatif (يا), souhait (ليت لعل لو), pronoms de 1re personne (انا نحن) et de 2e personne (انت…), points `!` et `؟`.
- `engineered_frame(df)` : assemble les 21 features numériques (comptes passés au logarithme) pour les modèles.

### `src/modeling.py` — modélisation
- `WORD_TFIDF` / `CHAR_TFIDF` : paramètres fixes des deux vectoriseurs ; `word_vectorizer()` et `char_vectorizer()` les construisent.
- `load_split(name)` : charge les lignes préparées d'un split + le poème brut.
- `final_pipeline(C)` : **le modèle final** sous forme de `Pipeline` scikit-learn : `ColumnTransformer` (TF-IDF mots sur `text_nostop` + TF-IDF caractères sur `text_clean`) → `CalibratedClassifierCV(LinearSVC(class_weight="balanced"), method="sigmoid", ensemble=False)`. La calibration transforme les scores du SVM en probabilités.
- `linear_svc(pipe)` : récupère le LinearSVC à l'intérieur du pipeline (pour lire ses coefficients).
- `scores(y_true, y_pred)` : accuracy et macro-F1. `lexicon_rule(df)` : baseline qui prédit l'émotion dominante du lexique.

### `src/evaluation.py` — graphiques d'évaluation
- `plot_scores(table, ...)` : diagramme en barres comparant des modèles/représentations, avec lignes de référence (CNN 0,62 et AraBERT 0,77 de l'article).
- `plot_confusion(y_true, y_pred, ...)` : matrice de confusion (effectifs + pourcentages).
- `plot_contributions(tokens, ...)` : mots qui poussent le plus vers / contre l'émotion prédite.

### `src/explain.py` — explicabilité
Le modèle étant linéaire, son score est exactement : `score = constante + Σ (valeur TF-IDF × coefficient)`.
- `top_features(pipe, n)` : **explication globale**, les n-grammes avec les plus grands coefficients pour chaque émotion.
- `word_contributions(pipe, row, classe)` : **explication locale**, la contribution de chaque mot d'un poème. Chaque contribution de feature est répartie entre les mots qui l'ont produite (un bigramme est partagé entre ses 2 mots, un n-gramme de caractères entre les mots qui le contiennent). La somme des contributions + la constante redonne **exactement** le score du modèle.
- `token_contributions(...)` : la même chose, mot par mot dans l'ordre de lecture (pour colorer le texte dans l'application).

### `src/predict.py` — prédiction (déploiement)
- `load_model()` : charge `models/emotion_model.joblib` une seule fois (cache).
- `predict(texts)` : poème(s) brut(s) → émotion prédite + probabilité de chaque émotion.
- `explain(text)` : la même chose + la contribution de chaque mot.
- Ligne de commande : `python -m src.predict "poème"` (option `--explain` pour afficher les mots les plus influents).

---

## 6. `models/` — modèle entraîné

| Fichier | Contenu |
|---|---|
| `emotion_model.joblib` | Le pipeline final (vectoriseurs + LinearSVC calibré, C = 0,1), entraîné sur train + val (8 013 poèmes). 8 Mo. |
| `model_card.json` | Fiche du modèle : paramètres, score de validation croisée (0,618 ± 0,011), scores de validation de tous les modèles, version de scikit-learn, date. |
| `transformer_test_predictions.csv` | *(Créé seulement après exécution du notebook 07 sur Colab.)* Prédictions d'AraBERT sur le test. |

---

## 7. `reports/` — résultats

### Tableaux

| Fichier | Notebook | Contenu |
|---|---|---|
| `data_description.csv` | 02 | Description générale du jeu de données. |
| `data_quality_summary.csv` | 02 | Problèmes de qualité trouvés et action prévue. |
| `length_stats_by_emotion.csv` | 02 | Statistiques de longueur par émotion. |
| `characteristic_words_per_emotion.csv` | 02 | Mots les plus caractéristiques de chaque émotion. |
| `label_review_sample_50.csv` | 02 | 50 poèmes à ré-annoter à la main (colonnes `my_label`, `comment`). |
| `feature_comparison_val.csv` | 04 | Scores de validation de chaque représentation. |
| `model_comparison_val.csv` | 05 | Scores de validation de chaque modèle. |
| `grid_search_cv_results.csv` | 05 | Résultats de la validation croisée pour chaque valeur de C. |
| `metrics_test.json` | 06 | **Scores finaux sur le test** : accuracy 0,646, macro-F1 0,630, détail par classe et par longueur. |
| `test_predictions.csv` | 06 | Pour chaque poème du test : vraie émotion, prédiction, probabilités, correct ou non. |
| `top_features_per_emotion.csv` | 06 | Les 20 n-grammes les plus pondérés pour chaque émotion. |

### `reports/figures/` — un sous-dossier par notebook

| Sous-dossier | Figures |
|---|---|
| `01_collection/` | Schéma du flux de données. |
| `02_understanding/` | Distribution des classes, longueur des poèmes, émotion selon la longueur, diacritiques, mots fréquents, mots caractéristiques, nuages de mots, loi de Zipf, cohérence vers/mots, variantes orthographiques, bilan qualité (12). |
| `03_preparation/` | Lignes par étape de nettoyage, vocabulaire par étape, split stratifié, features χ², coût de la troncature, densité du lexique, features dérivées, corrélations, sur-échantillonnage (9). |
| `04_feature_engineering/` | Courbe de sélection χ², features stylistiques par émotion, comparaison des représentations (3). |
| `05_modeling/` | Réglage de C par validation croisée, comparaison des modèles avec lignes de référence (2). |
| `06_evaluation/` | Matrice de confusion, performance selon la longueur, n-grammes les plus pondérés, explication locale d'un poème par émotion (6). |

---

## 8. `app/` — application web

### `app/streamlit_app.py`
Interface lancée avec `streamlit run app/streamlit_app.py` :
1. une **zone de texte** pour coller un poème (un exemple est pré-rempli) et un bouton *Predict* ;
2. l'**émotion prédite** avec sa probabilité ;
3. un **diagramme en barres** des probabilités des 3 émotions ;
4. le **texte coloré** mot par mot (de droite à gauche) : bleu = pousse vers l'émotion prédite, orange = pousse contre ; l'intensité de la couleur suit l'importance du mot (valeur exacte au survol).

Si le texte est vide ou ne contient pas d'arabe, un message d'erreur s'affiche au lieu d'une prédiction.

---

## 9. `tests/` — tests automatiques

### `tests/test_pipeline.py`
Lancés avec `pytest -q` depuis la racine (7 tests) :

| Test | Ce qu'il vérifie |
|---|---|
| `test_prepare_text_matches_notebook_03` | Sur 50 poèmes tirés au hasard, `prepare_text` (à partir du texte brut) redonne **exactement** les colonnes de `poems_prepared.csv`. Garantit que l'application prépare le texte comme à l'entraînement. |
| `test_empty_text_rejected` (×3) | Un texte vide, fait d'espaces ou sans arabe lève une `ValueError`. |
| `test_probabilities_sum_to_one` | Les 3 probabilités prédites font 1 et l'émotion prédite est la plus probable. |
| `test_predict_rejects_empty_text` | `predict("")` est refusé. |
| `test_explanation_is_exact` | Constante + somme des contributions des mots = score du modèle, pour chaque émotion. |

Les tests qui utilisent le modèle sont ignorés (et non en échec) si `models/emotion_model.joblib` n'existe pas encore.

---

## 10. Ordre d'exécution

```bash
pip install -r requirements.txt
cd notebooks            # exécuter 01 → 02 → 03 → 04 → 05 → 06 (07 sur Colab)
cd ..
pytest -q               # tests
python -m src.predict "نص القصيدة"        # prédiction en ligne de commande
streamlit run app/streamlit_app.py       # application web
```
