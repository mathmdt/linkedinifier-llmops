# 01b · Dataset v2 : posts absurdes générés et réentraînement

> Statut : **terminé**. 1 498 paires fait banal → post absurde générées avec Gemini, puis le modèle a été réentraîné sur ces données (2 époques). Les posts collent au fait de départ (82 % des mots-clés du fait repris, contre 34 % avant) et ne tournent plus en boucle. Le modèle v2 n'est pas encore déployé.

## Pourquoi un dataset v2

Le modèle v1 écrivait des posts au ton LinkedIn, mais souvent sans rapport avec le fait tapé (voir `docs/03_fine_tuning_evaluation.md`). La cause venait des données :

- dans le dataset v1, chaque fait a été **déduit après coup** d'un vrai post Kaggle par Gemini ;
- un vrai post parle rarement d'un fait précis : seuls **27 %** des mots-clés du fait se retrouvent dans le post de référence ;
- le modèle a donc appris qu'un post n'a pas besoin de parler du fait.

Le dataset v2 inverse le sens de génération : on part d'un fait banal, et on demande à Gemini d'écrire le post à partir de ce fait. Le ton cible change aussi, d'après le brief `absurd_linkedin_dataset_english_emojis.docx` : des posts **absurdes et satiriques, écrits avec un sérieux total**. Un fait trivial y devient une leçon de leadership.

## Ce qui a été fait

- **Génération** (`scripts/generate_absurd_dataset.py` et `src/absurd_generation.py`), en deux temps avec `gemini-3.8-flash` :
  1. **les faits** : 16 catégories (cuisine, transports, animaux, bureau, etc.), environ 10 faits par appel. Chaque appel reçoit la liste des faits déjà générés, pour éviter les doublons. Un fait valide fait 4 à 18 mots et est écrit à la première personne, sans hashtag ni emoji.
  2. **les posts** : un appel par fait, avec le prompt système du brief, 6 des 10 exemples positifs du brief, ses 3 exemples négatifs et un **style tiré au hasard** (graine par fait, donc reproductible).
- **Le style tiré au hasard** sert à éviter des posts tous construits pareil :
  - le mécanisme comique (8 au choix) ;
  - la structure (révélation, crise, métaphore de CEO, étude de cas chiffrée, humble brag, leçons numérotées, lettre ouverte) ;
  - la longueur (50 à 80 mots, ou 100 à 130) ;
  - la dose d'emojis, le type d'ouverture et le type de fin.
- **Validation de chaque post** : 40 à 150 mots, 1 à 5 hashtags, au moins un mot-clé du fait repris, pas d'annonce de la blague (« satire », « irony », « joke »…), pas de préambule d'assistant (« Here is your post »). Un post invalide est régénéré.
- **Diversité** : le prompt liste les tournures déjà trop vues (« Most people see X. I saw Y. », « masterclass », « Drop your thoughts below »), et le script affiche à la fin les ouvertures les plus fréquentes.
- **Hashtag rééquilibré** : `#OperationalExcellence` apparaissait dans 31 % des posts. Deux fois sur trois, il est remplacé par un autre hashtag du même registre (`rebalance_hashtag`, déterministe). Il reste dans 10 % des posts.
- **Upload** (`scripts/upload_to_gcp.py --dataset v2`, par défaut) : `gs://sanluma-llmops/linkedinifier/absurd_pairs.csv` et table BigQuery `sanluma.absurd_pairs`. La pipeline lit désormais ce fichier (`RAW_DATASET_URI` dans `src/constants.py`). Le dataset v1 reste disponible (`RAW_DATASET_URI_V1`).
- **Nouvelle métrique de pertinence** dans l'évaluation (`keyword_overlap`) : la part des mots-clés du fait (mots de 4 lettres ou plus, hors mots vides, ramenés à leurs 5 premières lettres) qu'on retrouve dans le post. Elle est mesurée sur la réponse du modèle (`response_fact_overlap`) et sur le post de référence (`reference_fact_overlap`).

## Décisions

- **Les 10 faits d'exemple du brief ne sont pas dans l'entraînement.** On peut ainsi tester le modèle sur des faits qu'il n'a jamais vus.
- **Le prompt système du brief est repris mot pour mot**, pour coller au ton attendu.
- **2 époques**, comme pour v1. La loss de validation finale (1,72) est plus basse que celle d'entraînement (1,92) : pas de surapprentissage visible.
- **Mêmes hyperparamètres et même décodage que v1** (QLoRA r=8, lr 2e-4, temperature 0.7, top_p 0.9, `GeneratedOnlyRepetitionPenalty` de 1,1) : seules les données changent, donc la comparaison est directe.
- **Le post-traitement respecte maintenant les sauts de ligne du modèle.** Le dataset v1 n'avait aucun retour à la ligne, et le post-traitement recollait tout sur une seule ligne avant la mise en page. Le modèle v2 écrit lui-même ses paragraphes et ses listes 1️⃣ 2️⃣ 3️⃣. Ces listes se retrouvaient au milieu d'un paragraphe (« …in action: 1️⃣ High-value assets… »). Désormais :
  - `truncate_repetitions` et `trim_incomplete_sentence` gardent les sauts de ligne ;
  - `format_linkedin` ne fusionne jamais deux lignes du modèle dans un même paragraphe ;
  - une ligne qui commence par un emoji chiffre (1️⃣) est une puce : elle garde son emoji, sans « • » devant ;
  - un emoji isolé après un point (« shop. 🥪 ») reste avec sa phrase.

  Sur les 150 posts de test, aucun mot n'est perdu ou ajouté : seule la mise en page change. Sur les sorties v1, sans saut de ligne, le résultat ne change que pour 3 posts sur 100 (un emoji final qui reste désormais avec sa phrase).

## Comment relancer

```bash
uv run python -m scripts.generate_absurd_dataset --n-facts 20     # pilote (quelques centimes)
uv run python -m scripts.generate_absurd_dataset --n-facts 1500   # dataset complet (~2,50 $), reprend là où il s'est arrêté
uv run python -m scripts.generate_absurd_dataset --n-facts 1500 --export-only   # reconstruit le CSV sans appel à Gemini
uv run python -m scripts.upload_to_gcp                            # GCS + BigQuery sanluma.absurd_pairs
uv run python -m scripts.pipeline_runner --epochs 2 --wait        # réentraînement complet (~2 h 20, ~3,30 $)
```

Les faits et les posts sont sauvegardés au fil de l'eau dans `data/processed/absurd_facts.jsonl` et `absurd_pairs.jsonl`.

## Résultats

### Dataset

| | Valeur |
|---|---|
| Paires valides | **1 498** sur 1 500 (2 faits rejetés) |
| Mots par post | 94 en moyenne (5e centile : 66, 95e centile : 124) |
| Mots-clés du fait repris dans le post | **72 %** (27 % pour le dataset v1) |
| Posts sans aucun mot du fait | 0 % |
| Faits en double | 0 |
| Équilibre | 90 à 100 faits par catégorie, 191 à 233 posts par structure |
| Ouverture la plus fréquente | 2 % des posts |
| Posts qui finissent par une question | 25 % |
| Coût Gemini | environ **2,50 $** (faits 0,15 $, posts 2,37 $ avec les pilotes) |

### Réentraînement (run `linkedinifier-training-pipeline-20261109192149`)

- Découpage : 1 348 paires d'entraînement (dont 135 de validation) et 150 de test.
- Loss d'entraînement : **1,92**. Loss de validation : **1,72**.
- Durées : fine-tuning 1 h 47, prédiction 27 min, évaluation 4 min, soit 2 h 19 au total.

### Comparaison avec le modèle v1

Le post-traitement actuel est appliqué aux deux modèles. Les jeux de test ne sont pas les mêmes (100 vrais posts pour v1, 150 posts générés pour v2), mais les écarts sont nets.

| | Modèle v1 | **Modèle v2** |
|---|---|---|
| Mots-clés du fait repris dans le post | 34 % | **82 %** |
| Posts sans aucun mot du fait | 24 % | **0,7 %** |
| Boucles dans la sortie brute (même ouverture ≥ 4 fois) | 29 % | **0 %** |
| Sorties brutes coupées par la limite de tokens | 23 % | **0 %** |
| Longueur finale | 477 car. | **702 car.** (99 mots) |
| Posts de moins de 150 car. | 7 % | **0 %** |
| Hashtags par post | 3,1 | 2,9 |
| Posts avec emoji | 23 % | **63 %** (97 % dans les posts de test) |
| ROUGE / BLEU face à la référence | 0,10 / 0,05 | 0,15 / 0,08 |

Le modèle v2 reprend même plus de mots du fait (82 %) que les posts de référence de son jeu de test (73 %).

Exemples sur des faits du jeu de test :

> **Fait** : I squeezed the exact last drop of toothpaste onto my brush.
>
> **Post** : 9:14 AM.
>
> I squeezed the exact last drop of toothpaste onto my brush. Zero waste, zero friction in execution.
>
> That tube was running on a high-stakes budget with no margin for error—a microcosm of enterprise resource allocation under extreme market pressure. […]
>
> Are you optimizing your daily workflows?
>
> #AgileExecution #ResourceManagement #StrategicVision

> **Fait** : I bought a stainless steel butter knife at the cookware shop.
>
> **Post** : I bought a stainless steel butter knife at the cookware shop. 🥪
>
> I wasn’t just purchasing kitchen utensils; I was signing up for an entire operational restructuring of my breakfast workflows:
>
> 1️⃣ Efficiency increased by 42%.
>
> 2️⃣ Cross-functional synergy established with dairy spreadables in real time.
>
> 3️⃣ Total asset turnover ratio spiked from -0% to +76%.
>
> True visionaries don't wait until lunchtime—they disrupt their morning prep cycle before they even hit sourdough bread.
>
> #StrategicAssetManagement #ProcessOptimization #OperationsExcellence

### Limites connues

- **Ouvertures par une heure** (« 6:14 AM. », « 10:42 AM. ») : c'est le tic le plus fréquent du modèle, hérité des 19 % de posts du dataset qui commencent ainsi. Aucune ouverture ne dépasse 3 % des posts.
- **Phrases parfois très longues et un peu incohérentes**, surtout dans les posts longs. Ça reste dans le ton absurde voulu.
- **Moins d'emojis que dans les données** (63 % contre 97 %). Aucun emoji n'est ajouté après coup : on garde ceux que le modèle produit.
- **Données synthétiques** : le modèle imite le style de Gemini guidé par le brief, pas de vrais posts LinkedIn.
