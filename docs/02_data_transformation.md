# 02 · Transformation des données (session 2)

> Statut : **terminé**. Première pipeline Vertex AI (`linkedinifier-training-pipeline`) exécutée avec succès : 2 699 exemples d'entraînement et 300 de test.

## Objectif

Mettre les paires de la session 1 au format conversationnel attendu par le fine-tuning de Phi-3, les séparer en train et test, et faire tourner cette étape comme premier composant d'une pipeline Kubeflow sur Vertex AI Pipelines.

## Ce qui a été fait

- **Composant** `src/pipeline_components/data_transformation_component.py`, repris du cours (exercice Yoda) avec nos colonnes :
  - lit `gs://sanluma-llmops/linkedinifier/linkedin_pairs.csv`, le fichier qui a servi à charger `sanluma.linkedin_pairs` ;
  - convertit chaque paire en message `user` (le fait banal) et message `assistant` (le post LinkedIn) ;
  - sépare les données en 90 % train et 10 % test, avec la graine 42 ;
  - écrit deux artefacts CSV avec une colonne `messages`, sérialisée en JSON pour que les étapes suivantes la relisent avec `json.loads`.
- **Pipeline** `src/pipelines/model_training_pipeline.py`. Pour l'instant, elle ne contient que cette étape. Le fine-tuning, la prédiction et l'évaluation viendront à la session 3.
- **Lanceur** `scripts/pipeline_runner.py` : compile la pipeline, la soumet à Vertex AI et peut attendre la fin du run (`--wait`).
- **Tests** `tests/test_pipeline_components.py` : taille du split, format des messages, reproductibilité, absence de recouvrement entre train et test.

Exemple de ligne produite :

```json
[{"role": "user", "content": "I scrolled on my phone instead of going to bed early last night."},
 {"role": "assistant", "content": "Why don't we keep the promises we make to ourselves? We are taught in school that it is best to be honest… #Indistractable #HumanBehavior"}]
```

## Décisions

- **Lecture depuis le CSV sur GCS** plutôt que depuis BigQuery, comme dans le cours. C'est le même fichier que celui de la table, et le composant reste simple : pas de client BigQuery ni de dépendance `db-dtypes` dans le conteneur.
- **Le message user contient seulement le fait**, sans consigne du type « Write a LinkedIn post about… ». C'est le même choix que pour Yoda : dans l'app, l'utilisateur tape directement son fait banal.
- **Split de 10 % (300 exemples)** : assez pour évaluer, sans priver l'entraînement de données.
- **`pandas<3` dans le composant.** Le cours demandait `pandas>=2.2.0`, ce qui installe aujourd'hui pandas 3. Or pandas 3 exige `fsspec>=2025.7`, alors que `datasets==4.0.0` impose `fsspec` 2025.3.0. Le premier run a échoué à la lecture du CSV (`ImportError`). Avec ce plafond, on obtient pandas 2.3.3.
- **Identifiants avec projet de quota explicite** (`src/gcp_auth.py`). Les ADC locaux facturent les quotas à un autre projet, où l'API Resource Manager est désactivée. Le SDK Vertex AI ne pouvait donc pas vérifier à qui appartient le bucket, et affichait à tort une alerte « bucket squatting ».

## Comment relancer

```bash
uv run pytest tests/test_pipeline_components.py         # test local du composant
uv run python -m scripts.pipeline_runner --wait         # compile, soumet et attend la fin
uv run python -m scripts.pipeline_runner --compile-only # écrit seulement linkedinifier-training-pipeline.json
uv run python -m scripts.pipeline_runner --no-cache     # force la réexécution des étapes
```

Les artefacts sont écrits sous `gs://sanluma-llmops/linkedinifier/vertexai-pipeline-root/`.

## Résultats

| | Valeur |
|---|---|
| Run | `linkedinifier-training-pipeline-20261109085233` (europe-west2) |
| Statut | SUCCEEDED, en 3 min 35 |
| `train_dataset` | 2 699 lignes |
| `test_dataset` | 300 lignes |

Le nombre de lignes est aussi enregistré dans les métadonnées des artefacts (`num_rows`), visible dans la console Vertex AI.
