# 03 · Fine-tuning, prédiction et évaluation (session 3)

> Statut : **terminé**. Phi-3-mini fine-tuné avec QLoRA sur 2 429 paires (2 époques), puis prédictions et évaluation sur 100 exemples de test, le tout dans la pipeline Vertex AI. Le modèle écrit des posts au ton LinkedIn, mais leur contenu s'éloigne encore souvent du fait de départ (voir « Limites »).

## Objectif

Ajouter à la pipeline de la session 2 les trois étapes qui produisent et jugent le modèle :

1. **fine-tuning** de Phi-3-mini-4k-instruct sur les paires fait banal → post ;
2. **prédiction** du modèle fine-tuné sur le jeu de test ;
3. **évaluation** des prédictions face aux vrais posts.

## Ce qui a été fait

- **Fine-tuning** (`src/pipeline_components/fine_tuning_component.py`), repris du cours (exercice Yoda) :
  - modèle de base quantifié en 4 bits (NF4) et adaptateurs LoRA (r=8, alpha=16) sur `o_proj`, `qkv_proj`, `gate_up_proj` et `down_proj`, soit 12,6 M de paramètres entraînés ;
  - 10 % du train mis de côté pour la validation : 2 429 exemples d'entraînement et 270 de validation ;
  - séquences de 512 tokens avec packing, batch de 4 et accumulation de gradient de 4 (batch effectif de 16) ;
  - hyper-paramètres, loss d'entraînement et loss de validation enregistrés dans les métriques Kubeflow, plus des fichiers TensorBoard ;
  - adaptateurs fusionnés dans le modèle de base en fp16 : l'artefact `model` est un modèle complet, prêt à être servi.
- **Prédiction** (`src/pipeline_components/inference_component.py`) : génère un post pour chaque fait du test et écrit `user_input`, `reference` et `extracted_response`.
- **Évaluation** (`src/pipeline_components/evaluation_component.py`) :
  - nettoie les hashtags de chaque sortie ;
  - calcule ROUGE, BLEU et la similarité de chaînes avec ragas, sans LLM juge ;
  - calcule des métriques de style : longueur, présence de hashtags, nombre de hashtags, présence d'emojis, à comparer aux vrais posts.
- **Post-traitement** (`src/post_processing.py`) : `clean_hashtags` supprime les doublons du bloc final de hashtags et en garde au plus 5. Les hashtags dans le corps du texte ne sont pas touchés. La même fonction servira dans le handler de l'endpoint (session 4).
- **Pipeline** : les quatre étapes s'enchaînent. Le fine-tuning et la prédiction tournent sur GPU T4.
- **Tests** : `tests/test_post_processing.py` couvre `clean_hashtags` et vérifie que la copie dans le composant d'évaluation reste identique.

## Décisions

- **GPU T4 en europe-west2.** C'est le seul GPU avec du quota d'entraînement dans une région européenne pour ce projet (14 T4, aucun L4 ni A100). Le T4 ne gère pas le bf16, donc les calculs se font en fp32 et le modèle fusionné est en fp16.
- **Image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel`.** Avec l'image torch 2.8 (CUDA 12.9), bitsandbytes 0.45 ne trouve pas de binaire compatible et retombe sur le CPU : le premier run a échoué. Torch 2.5.1 est de la même époque que les versions de transformers, peft et trl épinglées.
- **`max_seq_length=512`** au lieu de 64 pour Yoda. Avec le template Phi-3, un exemple fait 193 tokens en moyenne, 374 au 99e centile et 508 au maximum.
- **2 époques.** Un compromis entre le coût et la qualité sur un T4 : environ 2 h d'entraînement.
- **Le modèle fusionné plutôt que les adaptateurs seuls** : le déploiement de la session 4 est plus simple, au prix d'un artefact plus lourd (environ 7,6 Go).
- **Décodage à la prédiction.** Le premier run complet générait des posts sans fin, terminés par des dizaines de hashtags. Deux causes :
  - la génération ne s'arrêtait que sur `<|endoftext|>`, alors que Phi-3 termine son tour de parole par `<|end|>`. Les deux marqueurs sont maintenant des tokens d'arrêt ;
  - `repetition_penalty=1.1` pénalise aussi les tokens du prompt, dont `<|end|>`, ce qui décourageait le modèle de s'arrêter. La pénalité est supprimée, et le décodage glouton est remplacé par un échantillonnage léger (temperature 0,7, top_p 0,9, graine fixe).
- **Nettoyage des hashtags après génération.** Même avec ces corrections, environ 1 post sur 5 part encore en boucle de hashtags. Le nettoyage est déterministe et gratuit. Il est appliqué avant l'évaluation, et la sortie brute reste dans le CSV de résultats.
- **Pas de LLM juge pour l'instant.** Il n'existe pas un seul bon post pour un fait donné : ROUGE et BLEU restent faibles par nature et servent surtout à comparer les runs entre eux. Les métriques de style disent davantage si le modèle « écrit LinkedIn ».

## Comment relancer

```bash
uv run pytest                                                                    # tests unitaires
uv run python -m scripts.pipeline_runner --epochs 2 --max-samples 100 --wait     # run complet (~3 h, ~3 $)
uv run python -m scripts.pipeline_runner --max-train-samples 200 --epochs 1 \
       --max-samples 10 --wait                                                   # run court pour tester la plomberie (~20 min)
```

Vertex AI met les étapes en cache : si seule la prédiction ou l'évaluation change, le fine-tuning n'est pas refait. `--no-cache` force la réexécution de tout.

## Résultats

Run de référence : fine-tuning `linkedinifier-training-pipeline-20261109100326`, prédiction `…-20261109132533`, évaluation `…-20261109144320`.

**Fine-tuning** (2 époques, 2 h 16 au total, dont 2 h 06 d'entraînement) :

| | Run court (180 exemples, 1 époque) | Run complet |
|---|---|---|
| Loss d'entraînement | 2,86 | **2,38** |
| Loss de validation | 2,92 | **2,29** |

**Prédiction et évaluation** (100 exemples de test) :

| | Décodage initial | Décodage corrigé | **+ nettoyage des hashtags** | Vrais posts |
|---|---|---|---|---|
| Longueur moyenne | 1 361 car. | 999 car. | **793 car.** | 690 car. |
| Posts avec hashtag | 99 % | 70 % | **70 %** | 79 % |
| Hashtags par post | 36 | 19 | **6,5** | 4 |
| Posts avec emoji | 71 % | 26 % | **26 %** | 28 % |
| ROUGE | 0,087 | 0,097 | **0,100** | — |
| BLEU | 0,019 | 0,046 | **0,049** | — |
| Similarité de chaînes | 0,220 | 0,224 | **0,226** | — |

Exemple de sortie :

> **Fait** : I had to talk to someone on the phone today.
>
> **Post** : I had to talk to someone on the phone today. I had to make a call to a client who is having issues with a piece of software I wrote. I had to ask for help. I had to admit that I didn't know what to do. […] I am a big believer in the power of vulnerability. […] So go ahead and be vulnerable. Ask for help. Learn. Grow. Make mistakes. Take risks. Be human. #justQ 🖤🖤🖤

## Limites

Ce sont surtout des limites des données, à traiter en priorité 2. Le dataset v2 et le réentraînement corrigent les deux premières : voir [`01b_dataset_v2.md`](01b_dataset_v2.md).

- **Le contenu s'éloigne souvent du fait de départ.** Beaucoup de faits générés par Gemini sont très courts ou génériques (« I read… » dans 13 % des cas), si bien que le modèle apprend à écrire un post LinkedIn quelconque plutôt qu'un post sur ce fait.
- **Pas de sauts de ligne.** Les posts du dataset Kaggle ont perdu leurs retours à la ligne : le modèle ne peut donc pas les apprendre.
- **Une partie des posts du dataset ne sont pas « inspirants »** (annonces, offres d'emploi, partages d'articles).
- **4 sorties sur 100 ne contiennent que des hashtags.**
