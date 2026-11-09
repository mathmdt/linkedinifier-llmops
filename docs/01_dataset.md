# 01 · Dataset (session 1)

> Statut : **terminé**. 2 999 paires `input` → `output` dans BigQuery (`sanluma.linkedin_pairs`) et sur Cloud Storage.
>
> Ce dataset v1 a été remplacé par le **dataset v2** (posts absurdes générés à partir des faits) : voir [`01b_dataset_v2.md`](01b_dataset_v2.md).

## Objectif

Construire une table de paires `input` (fait banal) → `output` (post LinkedIn), chargée dans BigQuery et en CSV sur Cloud Storage, prête pour la pipeline.

## Source

- **Dataset** : [LinkedIn Influencers' Data](https://www.kaggle.com/datasets/shreyasajal/linkedin-influencers-data) (Kaggle, `shreyasajal/linkedin-influencers-data`)
- **Fichier** : `influencers_data.csv`
- **Téléchargement** : `scripts/download_dataset.py` (kagglehub). Le dataset est public, aucun identifiant Kaggle n'a été nécessaire.

## Exploration

| Indicateur | Valeur |
|---|---|
| Lignes | 34 012 |
| Colonnes | 19 |
| Posts avec texte (`content`) | 31 996 |
| Auteurs | 69 influenceurs |
| Langue | anglais quasi exclusivement |
| Longueur max d'un post | 1 394 caractères (tronqué à la source) |
| Longueur médiane | ≈ 226 caractères |

Colonnes utiles : `content` (texte du post), `reactions`, `comments`, `num_hashtags`, `name`.

## Problèmes repérés

Les trois problèmes prévus :

1. **Marqueur "…see more"** : 16 500 posts finissent par ce texte, laissé par le scraping.
2. **Posts coupés** : certains s'arrêtent au milieu d'une phrase.
3. **Doublons** : 757 doublons exacts, 928 une fois la casse et les espaces ignorés.

Et quatre autres, découverts pendant le nettoyage :

4. **URL** : 6 386 posts contiennent des liens (`lnkd.in/...`). Le modèle apprendrait à inventer des liens.
5. **Posts non anglais** : LinkedIn ajoute « See translation » sous ces posts (72 posts, en hébreu par exemple).
6. **Emojis corrompus** : 75 posts contiennent `��` (caractère `U+FFFD`), des emojis perdus au scraping.
7. **Caractères invisibles** (`‬`, `​`…) en fin de texte, qui faussent le test de fin de phrase.

Les sauts de ligne ont aussi disparu à la source : les paragraphes sont séparés par plusieurs espaces. On ne peut pas les reconstituer de façon fiable.

## 1. Nettoyage et sélection

Script : `scripts/prepare_dataset.py`. Fonctions pures dans `src/data_processing.py`, testées dans `tests/test_data_processing.py`.

| Filtre | Posts restants |
|---|---:|
| Lignes brutes | 34 012 |
| Contenu non vide | 31 996 |
| Sans « See translation » (non anglais) | 31 924 |
| Sans emoji corrompu (`U+FFFD`) | 31 849 |
| Nettoyés (« …see more », URL, caractères invisibles, espaces) | 31 835 |
| Dédupliqués (casse et espaces ignorés) | 30 907 |
| Longueur entre 300 et 1 400 caractères | 11 155 |
| Fin propre (ponctuation, hashtag ou emoji) | 9 863 |
| **Top 3 000 par engagement, 150 posts max par auteur** | **3 000** |

Sortie : `data/processed/posts_clean.csv` (`post_id, author, output, reactions, comments`). Le `post_id` (`post_XXXXX`) reprend le numéro de ligne du CSV Kaggle.

| Indicateur sur les 3 000 posts | Valeur |
|---|---|
| Longueur | médiane 591, moyenne 674, de 300 à 1 299 caractères |
| Engagement (réactions + commentaires) | médiane 291, de 79 à 68 422 |
| Auteurs | 55, dont 11 au plafond de 150 posts |
| Part des 10 premiers auteurs | 50 % |
| Posts avec hashtag / emoji | 77 % / 20 % |

### Décisions

- **300 à 1 400 caractères** : un post assez long pour avoir le style LinkedIn, sans dépasser la longueur maximale de la source.
- **Fin propre** : une ponctuation (`.!?…)"”’`), un hashtag ou un emoji. Les posts finissant par `:` ou `,` sont considérés comme coupés.
- **URL supprimées**. Une phrase qui finissait par « …here: » devient alors une fin non propre, et le post est écarté.
- **Doublons** : on garde la copie la plus engageante.
- **Plafond de 5 % par auteur (150 posts)** au lieu de 10 %. Avec 10 %, les comptes d'analyse (finance avec Mohamed El-Erian, santé avec Bertalan Meskó) pesaient 300 posts chacun, et leur ton est loin du style « thought leader » visé. À 5 %, on passe de 47 à 55 auteurs.

## 2. Génération des inputs avec Gemini

Script : `scripts/generate_inputs.py`. Prompt et validation dans `src/input_generation.py`, testés dans `tests/test_input_generation.py`.

### Modèle

Chaque modèle Flash récent a été testé par un vrai appel, région par région :

| Modèle | europe-west2 | europe-west1 / west4 | global |
|---|---|---|---|
| gemini-3.8 / 3.7 / 3.6-flash | ✗ | ✗ | ✓ |
| gemini-3.5-flash | ✓ | ✗ | ✓ |
| gemini-3.5 / 3.1-flash-lite | ✗ | ✗ | ✓ |
| gemini-2.5-flash (et lite) | ✗ | ✗ | ✗ |

**Choix : `gemini-3.8-flash`, location `global`**, le Flash le plus récent disponible. Seul `gemini-3.5-flash` tourne en `europe-west2`, mais la donnée est publique, donc rester dans la région n'apporte rien, et il est environ deux fois plus cher. Réglages : `temperature=0.7`, `thinking_level=LOW` (aucun token de réflexion consommé).

### Prompt

Instruction système :

```text
You reverse-engineer LinkedIn posts. Given an inspirational LinkedIn post, write the small, boring, everyday fact that could have inspired its author to write it.

Rules for the fact:
- English, exactly one sentence, first person ("I", "my", "me").
- Fewer than 20 words.
- Deliberately ordinary and concrete: a mundane event or observation, as you would text it to a friend.
- Never use LinkedIn vocabulary (leadership, lesson, growth, mindset, journey, success, inspire, passion, grateful, humbled, resilience...).
- No hashtags, no emojis, no quotes, no names of companies or people.
- Do not summarise the post's message or moral: only state the trivial trigger.

Answer with the sentence only.
```

Le message utilisateur contient 3 exemples few-shot (`POST:` … `FACT:`), puis le post à traiter. Les exemples sont inventés, pour ne pas reprendre de posts du dataset :

| Post (début) | Fait attendu |
|---|---|
| *This morning, my 6-year-old refused to put on her shoes. For 20 minutes…* | My daughter took twenty minutes to put her shoes on this morning. |
| *I've been rejected 147 times. Yesterday, the 148th investor said yes…* | I got another email from someone saying no to my request. |
| *Our coffee machine broke on Monday. By Wednesday, people from three different departments…* | The coffee machine at my office has been broken since Monday. |

### Validation et robustesse

- **Contrôle de chaque fait** : une seule phrase, première personne (I, me, my, we, our…), moins de 20 mots, pas de vocabulaire LinkedIn, pas de hashtag ni d'emoji. Si une règle n'est pas respectée, le fait est regénéré, jusqu'à 3 essais.
- **Traitement par lots** de 16 requêtes en parallèle.
- **Retries avec backoff exponentiel** sur les erreurs 429 et 5xx, et un timeout de 60 s par appel. Sans ce timeout, un appel réseau suspendu a bloqué le premier run complet pendant 40 heures.
- **Sauvegarde incrémentale** dans `data/processed/pairs.jsonl` après chaque lot. Une relance ne génère que les posts sans fait valide.
- **Projet de quota forcé** sur `agentics-workflows-510809` : les identifiants ADC locaux pointaient vers un autre projet, où l'API n'est pas activée.

### Coût

| | Valeur |
|---|---|
| Appels Gemini | 3 083 (regénérations comprises) |
| Tokens | 1,75 M en entrée (≈ 550 par post, few-shot compris), 42 k en sortie |
| **Coût total** | **≈ 1,47 $** |

Le coût est calculé à partir des prix publics relevés sur des sites tiers (0,75 $ / 3,75 $ par million de tokens en entrée / sortie). Il faut le confirmer dans la facturation GCP.

## 3. Upload sur Cloud Storage et BigQuery

Script : `scripts/upload_to_gcp.py`.

- **Fichier** : `gs://sanluma-llmops/linkedinifier/linkedin_pairs.csv` (2,3 Mo).
- **Table** : `agentics-workflows-510809.sanluma.linkedin_pairs` (EU), chargée depuis le fichier GCS. Chaque lancement remplace la table, il n'y a donc pas de doublons en cas de relance.

| Colonne | Type | Mode |
|---|---|---|
| `input` | STRING | REQUIRED |
| `output` | STRING | REQUIRED |
| `post_id` | STRING | REQUIRED |
| `author` | STRING | REQUIRED |

Le script lance une requête de contrôle (lignes, posts distincts, auteurs, longueurs) et vérifie que le nombre de lignes chargées correspond au CSV local.

## Comment relancer

```bash
uv sync
cp .env.example .env                              # projet, région, bucket, dataset
uv run python scripts/validate_gcp_setup.py       # vérifie Vertex AI, GCS et BigQuery
uv run python scripts/download_dataset.py         # data/raw/influencers_data.csv
uv run python scripts/prepare_dataset.py          # data/processed/posts_clean.csv
uv run python scripts/generate_inputs.py --limit 20   # pilote sur 20 posts
uv run python scripts/generate_inputs.py          # tous les posts (reprend là où il s'est arrêté)
uv run python scripts/upload_to_gcp.py            # GCS + table BigQuery
uv run pytest                                     # tests du nettoyage et de la validation
```

Pour tout regénérer avec un autre prompt, supprimer `data/processed/pairs.jsonl` avant de relancer `generate_inputs.py`.

## Résultats

**2 999 paires valides sur 3 000.** Un seul post est exclu (`post_02113`) : Gemini y répond toujours « Someone came into the emergency room… », qui n'est pas à la première personne.

| Indicateur | Valeur |
|---|---|
| Paires | 2 999 |
| Auteurs | 55 |
| Mots par input | moyenne 11,3, max 19 |
| Caractères par output | moyenne 674 |

Exemples :

| Input (fait banal) | Output (début du post) | Auteur |
|---|---|---|
| I didn't have time to cook dinner tonight. | *Do you feel like you're overwhelmingly busy? Like you never have enough time. You are not alone…* | Carson Tate |
| I went for a walk at lunch without my phone. | *In a world where external demands and a cacophony of noise bombard us, taking the time to turn inward…* | Amy Blaschka |
| I spent all morning answering emails and chat messages instead of doing my actual work. | *There are two kinds of work: "reactive" work and "reflective" work…* | Nir Eyal |
| I finally traded in my old Camry for a nicer car. | *If opportunity doesn't knock, build a door!…* | Chantel Soumis |
| I stayed late at work again even though there were free donuts in the kitchen. | *What is "great employee morale"? Is it free food and snacks, morale events, swag…* | Nick Ciubotariu |
| I checked the price of oil on my phone this morning. | *Despite the production cut, WTI oil is back below $20…* | Mohamed El-Erian |

### Limites connues

- **Pas de sauts de ligne** : les posts appris sont d'un seul bloc, sans la mise en forme aérée typique de LinkedIn.
- **Inputs parfois génériques** : 13 % commencent par « I read… », car beaucoup de posts réagissent à l'actualité. 41 inputs sont en double, avec des posts différents.
- **« today »** apparaît dans 37 % des inputs. Le modèle fine-tuné risque d'en abuser.
- **Quelques faits reprennent un détail du post** (par exemple « Tacosaurus Rex ») ou en résument le sujet au lieu d'un déclencheur banal.
- **Tous les posts ne sont pas « inspirants »** : le tri par engagement garde des commentaires d'actualité (finance, santé), même avec le plafond par auteur.
