# 00 · Vue d'ensemble

## Le projet

Le LinkedIn-ifier est un petit LLM fine-tuné qui transforme un fait banal du quotidien en post LinkedIn ultra inspirant, dans le style des "thought leaders".

| | Exemple |
|---|---|
| **Input** | `My coffee machine broke this morning.` |
| **Output** | `This morning, my coffee machine broke. ☕ And it taught me more about resilience than any MBA. Here's what I learned 👇 ...` |

## Pourquoi ce sujet

- **Consigne du cours** : construire un flux LLMOps de bout en bout (mêmes étapes que le cours) sur un cas d'usage de génération de texte de notre choix.
- **Texte → texte**, comme l'exercice Yoda : on réutilise la même pipeline, seule la donnée change.
- **Dataset existant** : de vrais posts LinkedIn, aucune sortie à inventer à la main.
- **Démo parlante** : tout le monde reconnaît le style.

## Principe du dataset

On part de vrais posts LinkedIn (les **outputs**). Pour chaque post, un LLM (Gemini sur Vertex AI) reconstitue le fait banal d'origine en une phrase (les **inputs**). Le modèle apprend ensuite le sens fait banal → post.

Le **dataset v2** fait l'inverse : Gemini part d'un fait banal et écrit un post absurde, au sérieux total, à partir de ce fait. Le modèle actuel est entraîné sur ce dataset (voir [01b_dataset_v2.md](01b_dataset_v2.md)).

## Les étapes

| Doc | Étape | Session |
|---|---|---|
| [01_dataset.md](01_dataset.md) | Récupération, nettoyage, génération des inputs, BigQuery | 1 |
| [01b_dataset_v2.md](01b_dataset_v2.md) | Dataset v2 de posts absurdes générés, réentraînement | 1 et 3 |
| [01c_dataset_v2_quality.md](01c_dataset_v2_quality.md) | Qualité du dataset v2 : structure, diversité, fuite train/test, annotation humaine | 1 |
| [02_data_transformation.md](02_data_transformation.md) | Format chat, split train/test, Cloud Storage | 2 |
| [03_fine_tuning_evaluation.md](03_fine_tuning_evaluation.md) | Fine-tuning LoRA, prédiction, évaluation | 3 |
| [03b_real_world_tests.md](03b_real_world_tests.md) | Tests réels du modèle v2 sur de nouveaux faits (Colab, sans endpoint) | 3 |
| [04_deployment_app.md](04_deployment_app.md) | Model Registry, Endpoint, app Chainlit | 4 |
| [05_monitoring.md](05_monitoring.md) | Monitoring de l'app avec Langfuse (traces, latence, erreurs, retours implicites) | 5 |

## Choix techniques

- **Modèle de base** : `microsoft/Phi-3-mini-4k-instruct`, le même que dans le cours.
- **Méthode** : LoRA (PEFT + TRL), quantification 4 bits.
- **Infra** : projet GCP du cours (`agentics-workflows-510809`), Vertex AI Pipelines.

## Format de chaque doc d'étape

Objectif · Ce qui a été fait · Décisions et pourquoi · Comment relancer · Résultats.
