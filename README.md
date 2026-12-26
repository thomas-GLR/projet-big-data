# Prédiction du niveau de dépression (DASS-42) : projet MLOps

**Projet BI/DATA, mise en production et déploiement continu** | 5A APP, 2025-2026 | Enseignant : Haytham Elghazel

## Résumé

Le projet prédit le **niveau de dépression d'une personne parmi cinq** (normal, léger, modéré, sévère, extrêmement sévère) à partir de **8 questions** du questionnaire DASS-42, au lieu des 14 qui composent l'échelle de dépression, et de 11 variables démographiques.

| | |
|---|---|
| **Tâche** | Classification multiclasse, 5 niveaux |
| **Données** | 39 775 réponses, 28 772 après nettoyage |
| **Sélection des questions** | mRMR + ExtraTrees, puis comparaison des 1 023 combinaisons possibles |
| **Modèle retenu** | Régression logistique (L1, `C=0.1`, solveur `saga`) |
| **Score sur le jeu de test (20 %)** | **Accuracy 81,9 %, F1 macro 0,779** |
| **Mise en production** | FastAPI, Streamlit, Evidently, n8n + LLM, Docker Compose |

> Projet pédagogique : le résultat n'est pas un diagnostic médical.

## Données

Source : [Depression Anxiety Stress Scales Responses](https://www.kaggle.com/datasets/lucasgreenwell/depression-anxiety-stress-scales-responses) (Kaggle), collectées en ligne entre 2017 et 2019. Les variables sont décrites dans `donnees_brut/codebook.txt`.

### Nettoyage

| Lignes supprimées | Nombre |
|---|---:|
| Test rempli en 120 secondes ou moins | 2 494 |
| La personne dit connaître un mot inventé (VCL6, VCL9, VCL12) | 4 573 |
| Réponses presque toutes identiques (variance ≤ 0,05) | 278 |
| Âge inférieur à 17 ans ou supérieur à 90 ans | 3 616 |
| Genre non renseigné | 42 |

### Variable cible

La cible est calculée à partir du score de dépression, somme des 14 questions de l'échelle (notées de 0 à 3) :

| Classe | Niveau | Score | Part des données |
|:---:|---|:---:|---:|
| 0 | Normal (`None`) | 0 – 9 | 23,1 % |
| 1 | Léger (`Mild`) | 10 – 13 | 10,4 % |
| 2 | Modéré (`Moderate`) | 14 – 20 | 18,9 % |
| 3 | Sévère (`Severe`) | 21 – 27 | 16,7 % |
| 4 | Extrêmement sévère (`Extremely severe`) | 28 et plus | 30,8 % |

## Méthode

Les expérimentations sont dans `scripts/model_selector.ipynb`, l'entraînement final dans `projet.ipynb`.

### 1. Prétraitement

- `TargetEncoder` multiclasse sur 8 variables catégorielles : études, zone d'habitation, genre, main dominante, religion, orientation, origine et statut marital. Chacune donne 5 colonnes, une par niveau.
- `LabelEncoder` sur la variable binaire `voted`.
- `StandardScaler` sur l'ensemble des variables.

L'ACP a été testée puis **écartée** : elle ne réduisait pas suffisamment la dimension.

### 2. Sélection des questions

1. **mRMR** (*minimum Redundancy, Maximum Relevance*) choisit 10 questions parmi les 42.
2. **ExtraTreesClassifier** (100 arbres) fournit un second classement, fondé sur la dispersion de l'importance de chaque question d'un arbre à l'autre. Les 10 premières sont gardées.
3. Les deux classements sont fusionnés en alternance pour obtenir 10 questions candidates.
4. Les **1 023 combinaisons** de ces 10 questions sont évaluées avec une régression logistique.

Les 8 questions retenues sont **Q3, Q10, Q13, Q16, Q26, Q34, Q37 et Q38**. Avec les variables démographiques encodées, le modèle reçoit 51 variables.

ExtraTrees sert uniquement à sélectionner les questions, ce n'est pas le modèle de prédiction.

### 3. Comparaison des modèles

Validation croisée stratifiée à 5 plis, avec les 10 questions candidates et les hyperparamètres initiaux. Le hold-out correspond à 15 % des données, mises de côté avant la validation croisée.

| Modèle | Accuracy (CV) | F1 macro (CV) | Accuracy (hold-out) | AUC (hold-out) |
|---|---:|---:|---:|---:|
| **Régression logistique** | **0,851** | **0,816** | **0,855** | **0,977** |
| MLP | 0,840 | 0,802 | 0,848 | 0,975 |
| Random Forest | 0,813 | 0,754 | 0,820 | 0,968 |
| Naive Bayes gaussien | 0,723 | 0,692 | 0,738 | 0,940 |

Les deux meilleurs modèles ont ensuite été optimisés par `GridSearchCV` avec les 8 questions retenues, puis évalués sur un jeu de test de 10 % :

| Modèle optimisé | Accuracy | F1 macro | AUC |
|---|---:|---:|---:|
| **Régression logistique** (`C=0.1`, L1, `saga`) | **0,837** | **0,795** | **0,971** |
| MLP (une couche de 32 neurones, `tanh`, `alpha=0.01`) | 0,833 | 0,789 | 0,970 |

La **régression logistique** est retenue : elle obtient les meilleurs scores dans les deux comparaisons.

## Résultats du modèle final

Modèle entraîné dans `projet.ipynb` sur 80 % des données et évalué sur les 20 % restants (5 755 personnes, découpage stratifié) :

| Accuracy | Précision macro | Rappel macro | F1 macro |
|---:|---:|---:|---:|
| **0,819** | 0,781 | 0,778 | **0,779** |

| Niveau | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Normal | 0,90 | 0,92 | 0,91 |
| Léger | 0,62 | 0,57 | 0,59 |
| Modéré | 0,75 | 0,77 | 0,76 |
| Sévère | 0,71 | 0,72 | 0,71 |
| Extrêmement sévère | 0,93 | 0,92 | 0,92 |

Les niveaux extrêmes sont bien reconnus. Le niveau léger, le moins représenté et le plus étroit (4 points de score), est le plus difficile à prédire.

Ce score n'est pas directement comparable au 0,837 de la section précédente : le découpage entre entraînement et test n'est pas le même.

## Architecture

| Service | URL | Rôle |
|---|---|---|
| API FastAPI | http://localhost:8080/docs | Prédictions et enregistrement des retours |
| Streamlit | http://localhost:8081 | Questionnaire, résultat et page « Saisie Docteur » |
| Evidently | http://localhost:8082 | Rapports de dérive des données et de performance |
| n8n | http://localhost:5678 | Génération d'un rapport de synthèse par LLM (`gpt-4o-mini`) |

1. L'utilisateur remplit le questionnaire dans **Streamlit**.
2. **FastAPI** renvoie le niveau prédit et la probabilité de chaque niveau.
3. À la demande, **n8n** fait rédiger un rapport de synthèse en français, affiché dans Streamlit.
4. Sur la page « Saisie Docteur », un médecin indique le niveau réel, qui est ajouté à `data/prod_data.csv`.
5. Le code prévoit un réentraînement tous les 10 retours (voir [Limites connues](#limites-connues)).

### Structure du dépôt

```
├── docker-compose.yml        # Lance les quatre services
├── projet.ipynb              # Nettoyage, entraînement final, export des artefacts
├── scripts/
│   ├── model_selector.ipynb  # Sélection des questions et comparaison des modèles
│   └── utils.py              # Prétraitement, entraînement, évaluation
├── donnees_brut/             # Données brutes, données nettoyées, codebook
├── data/
│   ├── ref_data.csv          # Données de référence encodées (51 variables + cible)
│   └── prod_data.csv         # Prédictions corrigées par les retours
├── artifacts/                # Modèle, scaler et encodeurs (pickle)
├── serving/                  # API FastAPI
├── webapp/                   # Interface Streamlit
├── reporting/                # Rapports Evidently
└── n8n/workflow.json         # Workflow du rapport IA
```

### Endpoints de l'API

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/` | Statut de l'API |
| GET | `/health` | Vérifie que le modèle est chargé |
| GET | `/model-info` | Type du modèle et nombre de retours |
| POST | `/predict` | Prédit le niveau de dépression |
| POST | `/feedback` | Enregistre le niveau réel (0 à 4) |
| POST | `/webhook/feedback` | Variante de `/feedback` pour un appel externe |
| GET | `/feedback-form` | Ancien formulaire HTML oui/non, non utilisé par l'interface |

## Lancer le projet

Prérequis : [Docker Desktop](https://docs.docker.com/desktop/). Le modèle entraîné et les données sont déjà dans le dépôt.

```bash
docker compose up --build
```

Pour activer le rapport IA (facultatif), ouvrir n8n, où le workflow est importé au démarrage, puis associer au nœud « OpenAI - HTTP Request » un credential *Header Auth* : nom `Authorization`, valeur `Bearer <clé API OpenAI>`.

Pour réentraîner le modèle, exécuter `projet.ipynb` depuis la racine du dépôt. `scripts/model_selector.ipynb` nécessite en plus `mrmr_selection` et `tqdm`.
