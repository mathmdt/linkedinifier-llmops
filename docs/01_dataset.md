# 01 · Dataset (session 1)

> Statut : **en cours**. Exploration faite, nettoyage et génération des inputs à venir.

## Objectif

Construire une table de paires `input` (fait banal) → `output` (post LinkedIn), chargée dans BigQuery et en CSV sur Cloud Storage, prête pour la pipeline.

## Source

- **Dataset** : [LinkedIn Influencers' Data](https://www.kaggle.com/datasets/shreyasajal/linkedin-influencers-data) (Kaggle, `shreyasajal/linkedin-influencers-data`)
- **Fichier** : `influencers_data.csv`
- **Téléchargement** : `scripts/download_dataset.py` (kagglehub)

## Exploration

| Indicateur | Valeur |
|---|---|
| Lignes | 34 012 |
| Colonnes | 19 |
| Posts avec texte (`content`) | ≈ 32 000 |
| Auteurs | 69 influenceurs |
| Langue | anglais quasi exclusivement |
| Longueur max d'un post | 1 394 caractères (tronqué à la source) |
| Longueur médiane | ≈ 226 caractères |

Colonnes utiles : `content` (texte du post), `reactions`, `comments`, `num_hashtags`, `name`.

Style observé : environ 3 sauts de ligne par post, hashtags fréquents, emojis dans ≈ 10 % des posts.

## Problèmes repérés

1. **Marqueur "…see more"** : presque tous les posts finissent par ce texte, laissé par le scraping. À supprimer.
2. **Posts coupés** : certains s'arrêtent au milieu d'une phrase. On ne garde que ceux qui finissent proprement (ponctuation, hashtag ou emoji).
3. **Doublons** : ≈ 750 posts en double. À dédupliquer.

## Volume après nettoyage (estimation)

| Longueur gardée | Posts complets |
|---|---|
| 200 – 1 400 caractères | ≈ 13 800 |
| 300 – 1 400 caractères | ≈ 9 800 |
| 400 – 1 400 caractères | ≈ 7 200 |

## Décisions

- Garder les posts de **300 à 1 400 caractères** qui se terminent proprement.
- Sélectionner les **3 000 posts les plus engageants** (`reactions` + `comments`).
- Générer les inputs avec **Gemini (Vertex AI)** : une phrase courte et banale à la première personne.

## Comment relancer

```bash
uv run python scripts/download_dataset.py
```

Scripts à venir : `scripts/generate_inputs.py`, `scripts/upload_to_gcp.py`.

## Résultats

À compléter.
