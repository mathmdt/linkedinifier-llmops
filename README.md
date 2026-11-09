# LinkedIn-ifier

Fine-tuning d'un petit LLM pour transformer un fait banal du quotidien en post LinkedIn ultra inspirant.

> **Input** : `I missed my train this morning.`
> **Output** : `This morning, I missed my train. And it was the best thing that happened to me. 🚆 Here are 3 leadership lessons I learned 👇 ...`

Projet réalisé dans le cadre du cours LLMOps (Albert School). Il reproduit le pipeline de bout en bout vu en cours, adapté à un cas d'usage de génération de texte.

## Architecture

| Étape | Session du cours | Outils |
|---|---|---|
| Dataset | 1 | Kaggle, Gemini (Vertex AI), BigQuery, Cloud Storage |
| Transformation des données | 2 | Vertex AI Pipelines (KFP) |
| Fine-tuning, prédiction, évaluation | 3 | LoRA (PEFT/TRL), Vertex AI ML Metadata, Model Registry |
| Déploiement et application | 4 | Vertex AI Endpoints, Chainlit, Docker |
| Monitoring | 5 | Langfuse |

Le détail de chaque étape est documenté dans [`docs/`](docs/).

## Structure du repo

```
docs/          un résumé par étape (objectif, décisions, comment relancer, résultats)
data/          données locales (raw/, processed/), non versionnées
notebooks/     exploration
scripts/       scripts lancés à la main (téléchargement, génération, upload, pipeline)
src/           code de la pipeline Vertex AI (composants + définition)
app/           application Chainlit
tests/         tests unitaires
```

## Installation

```bash
uv sync
cp .env.example .env   # puis remplir les valeurs
```

Le dataset Kaggle est public et se télécharge sans identifiants. Si Kaggle en demande : kaggle.com → Settings → *Create New Token*, puis placer le fichier dans `~/.kaggle/kaggle.json` ou renseigner `KAGGLE_USERNAME` et `KAGGLE_KEY` dans `.env`.

Les accès GCP passent par les Application Default Credentials (`gcloud auth application-default login`).

## Lancer les étapes

### Session 1 · Dataset ([détails](docs/01_dataset.md))

```bash
uv run python scripts/validate_gcp_setup.py         # 0. vérifie l'accès à Vertex AI, GCS et BigQuery
uv run python scripts/download_dataset.py           # 1. CSV Kaggle → data/raw/
uv run python scripts/prepare_dataset.py            # 2. nettoyage + 3 000 posts → data/processed/posts_clean.csv
uv run python scripts/generate_inputs.py --limit 20 # 3a. pilote Gemini sur 20 posts
uv run python scripts/generate_inputs.py            # 3b. faits banals pour tous les posts → data/processed/linkedin_pairs.csv
uv run python scripts/upload_to_gcp.py              # 4. GCS + table BigQuery sanluma.linkedin_pairs
uv run pytest                                       # tests unitaires
```

`generate_inputs.py` sauvegarde au fil de l'eau dans `data/processed/pairs.jsonl` : en cas d'interruption, il suffit de le relancer.

### Session 2 · Transformation des données ([détails](docs/02_data_transformation.md))

```bash
uv run python -m scripts.pipeline_runner --wait     # pipeline Vertex AI : format chat + split train/test (90/10)
```

### Session 3 · Fine-tuning, prédiction et évaluation ([détails](docs/03_fine_tuning_evaluation.md))

```bash
uv run python -m scripts.pipeline_runner --epochs 2 --max-samples 100 --wait   # fine-tuning QLoRA sur T4, prédiction et évaluation (~3 h)
```

### Session 4 · Déploiement et application ([détails](docs/04_deployment_app.md))

```bash
uv run python -m scripts.register_model_with_custom_handler --model-uri gs://.../model   # Model Registry
uv run python -m scripts.deploy_endpoint            # endpoint T4 (~0,84 $/h), puis GCP_ENDPOINT_ID dans .env
uv run chainlit run app/main.py -w                  # app ThinkedIn sur http://localhost:8000
MOCK_MODE=1 uv run chainlit run app/main.py -w      # sans endpoint (gratuit) : vrais posts du modèle v2 sur ses 150 faits de test
uv run python -m scripts.deploy_endpoint --delete   # supprimer l'endpoint après la démo
```

```bash
uv run python -m scripts.evaluate_postprocessing    # gratuit : effet du post-traitement sur les prédictions existantes
```

La session 5 (monitoring avec Langfuse) sera ajoutée ensuite.

## Coûts du projet

Le projet GCP est partagé par la classe. Les montants sont des estimations faites à partir des tarifs publics de europe-west2, à vérifier dans Facturation → Rapports.

| Dépensé jusqu'ici (9 novembre) | Usage | Coût estimé |
|---|---|---|
| Gemini (génération des faits) | 3 015 posts, 1,75 M tokens | 1,50 $ |
| Fine-tuning sur T4 | environ 2,5 h, dont 3 runs échoués | 3,90 $ |
| Prédictions sur T4 | environ 1,2 h | 1,10 $ |
| Évaluations et frais de pipeline | 10 runs | 0,40 $ |
| Endpoint T4 | environ 1 h 20 | 1,10 $ |
| **Total** | | **environ 8 $** |

| Relance | Durée | Coût estimé |
|---|---|---|
| Pipeline complète (fine-tuning 2 époques, prédiction et évaluation) | environ 3 h | 3 à 4 $ |
| Prédiction et évaluation seules (fine-tuning en cache) | environ 35 min | moins de 1 $ |
| Évaluation seule | environ 2 min | quelques centimes |
| `evaluate_postprocessing` (prédictions existantes) | moins d'1 min | gratuit |
| Enregistrement d'un modèle (`register_model_with_custom_handler`) | 1 min | gratuit (stockage seul) |
| **Endpoint T4** (`deploy_endpoint`) | **environ 20 min de déploiement, puis à l'heure** | **environ 0,84 $/h tant qu'un modèle est déployé** |
| Régénération des faits avec Gemini | environ 1 h | environ 1,50 $ |
| Stockage GCS (modèles et artefacts) | — | environ 0,40 $ par mois |
