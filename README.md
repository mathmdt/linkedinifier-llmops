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

#### Dataset v2 · posts absurdes ([détails](docs/01b_dataset_v2.md))

Le modèle actuel est entraîné sur ce dataset : Gemini part d'un fait banal et écrit un post absurde à partir de ce fait.

```bash
uv run python -m scripts.generate_absurd_dataset --n-facts 20     # pilote
uv run python -m scripts.generate_absurd_dataset --n-facts 1500   # 1 500 faits et posts → data/processed/absurd_pairs.csv (~2,50 $)
uv run python scripts/upload_to_gcp.py                            # GCS + table BigQuery sanluma.absurd_pairs (--dataset v1 pour l'ancien)
```

#### Qualité du dataset v2 ([détails](docs/01c_dataset_v2_quality.md))

Gratuit et local (aucun appel à Gemini ni à Vertex AI) : structure, diversité, fuite entre entraînement et test, kit d'annotation humaine ([grille](docs/annotation_guide.md)).

```bash
uv run python -m scripts.dataset_quality.run_all    # 4 parties (~15 s) → data/processed/quality/ (dont annotation_A.xlsx et annotation_B.xlsx)
uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx   # accord entre annotateurs, une fois les fichiers remplis
```

### Session 2 · Transformation des données ([détails](docs/02_data_transformation.md))

```bash
uv run python -m scripts.pipeline_runner --wait     # pipeline Vertex AI : format chat + split train/test (90/10)
```

### Session 3 · Fine-tuning, prédiction et évaluation ([détails](docs/03_fine_tuning_evaluation.md))

```bash
uv run python -m scripts.pipeline_runner --epochs 2 --wait   # fine-tuning QLoRA sur T4, prédiction et évaluation (~2 h 20 avec le dataset v2)
```

### Session 4 · Déploiement et application ([détails](docs/04_deployment_app.md))

```bash
uv run python -m scripts.register_model_with_custom_handler --model-uri gs://.../model   # Model Registry
uv run python -m scripts.deploy_endpoint            # endpoint T4 (~0,84 $/h), puis GCP_ENDPOINT_ID dans .env
uv run uvicorn app.server:app --reload             # page LinkedOut Loud sur http://localhost:8000, chat Chainlit sur /chat
MOCK_MODE=1 uv run uvicorn app.server:app --reload # sans endpoint (gratuit) : vrais posts du modèle v2 sur ses 150 faits de test
uv run chainlit run app/main.py -w                  # chat LinkedOut Loud seul (mêmes modes MOCK_MODE / ECHO_MODE)
uv run python -m scripts.deploy_endpoint --delete   # supprimer l'endpoint après la démo
```

```bash
uv run python -m scripts.evaluate_postprocessing    # gratuit : effet du post-traitement sur les prédictions existantes
```

#### Tests réels sur Colab, sans endpoint

Le modèle v2 écrit des posts sur de nouveaux faits (faits du brief, vos faits, cas limites, sujets sensibles), comparé à Phi-3 sans fine-tuning. Liste des faits : `data/real_world_facts.csv`.

```bash
uv run python -m scripts.real_world_test prepare    # gratuit : faits, handler.py et prompts → gs://.../real_world/inputs/
# puis notebooks/real_world_test_colab.ipynb sur Colab (GPU T4 gratuit, ~0,90 $ pour télécharger le modèle depuis GCS)
uv run python -m scripts.real_world_test analyze    # gratuit : indicateurs et rapport → data/processed/real_world/report.md
uv run python -m scripts.real_world_test analyze --file ~/Downloads/results_v2.csv   # idem, à partir du CSV téléchargé depuis Colab
```

Résultats et verdict : [docs/03b_real_world_tests.md](docs/03b_real_world_tests.md).

### Session 5 · Monitoring ([détails](docs/05_monitoring.md))

Chaque génération (page et chat) est tracée dans Langfuse Cloud (plan Hobby gratuit) : fait, post, latence, erreurs, scores `hype`, `copied` et `remixed`. Clés `LANGFUSE_*` dans `.env` (voir `.env.example`) ; sans clés, le monitoring est coupé.

```bash
MOCK_MODE=1 uv run uvicorn app.server:app --reload   # gratuit : traces dans l'environnement "mock" de Langfuse
```

## Coûts du projet

Le projet GCP est partagé par la classe. Les montants sont des estimations faites à partir des tarifs publics de europe-west2, à vérifier dans Facturation → Rapports.

| Dépensé jusqu'ici (9 novembre) | Usage | Coût estimé |
|---|---|---|
| Gemini, dataset v1 (génération des faits) | 3 015 posts, 1,75 M tokens | 1,50 $ |
| Gemini, dataset v2 (faits et posts absurdes) | 1 500 faits, 1 520 posts avec les pilotes | 2,50 $ |
| Fine-tuning sur T4 | environ 4,3 h, dont 3 runs échoués et 1 h 47 pour v2 | 6,70 $ |
| Prédictions sur T4 | environ 1,6 h | 1,50 $ |
| Évaluations et frais de pipeline | 11 runs | 0,45 $ |
| Endpoint T4 | environ 1 h 20 | 1,10 $ |
| **Total** | | **environ 14 $** |

| Relance | Durée | Coût estimé |
|---|---|---|
| Pipeline complète sur le dataset v2 (fine-tuning 2 époques, prédiction et évaluation) | environ 2 h 20 | environ 3,30 $ |
| Prédiction et évaluation seules (fine-tuning en cache) | environ 35 min | moins de 1 $ |
| Évaluation seule | environ 2 min | quelques centimes |
| `evaluate_postprocessing` (prédictions existantes) | moins d'1 min | gratuit |
| Enregistrement d'un modèle (`register_model_with_custom_handler`) | 1 min | gratuit (stockage seul) |
| **Endpoint T4** (`deploy_endpoint`) | **environ 20 min de déploiement, puis à l'heure** | **environ 0,84 $/h tant qu'un modèle est déployé** |
| Régénération du dataset v2 avec Gemini | — | environ 2,50 $ |
| Stockage GCS (modèles et artefacts) | — | environ 0,40 $ par mois |
