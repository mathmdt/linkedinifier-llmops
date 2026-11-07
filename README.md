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

Le téléchargement du dataset nécessite une clé API Kaggle : kaggle.com → Settings → *Create New Token*, puis placer le fichier dans `~/.kaggle/kaggle.json` ou renseigner `KAGGLE_USERNAME` et `KAGGLE_KEY` dans `.env`.

## Lancer les étapes

```bash
uv run python scripts/download_dataset.py   # 1. récupère le CSV Kaggle dans data/raw/
```

Les étapes suivantes seront ajoutées au fur et à mesure.
