# 01c · Qualité du dataset v2

> Statut : **mesures automatiques terminées, annotation humaine à faire**. Le dataset v2 est propre (0 erreur, 0 doublon) et bien équilibré. Il n'y a pas de quasi-doublons entre posts, et la fuite entre entraînement et test est faible : elle ne gonfle pas le score du modèle v2. Son vrai défaut est un ensemble de **tics de génération** : un post sur deux contient une heure, et 44 % de ces heures finissent en « :14 ».

## Objectif

Évaluer la qualité des 1 498 paires « fait banal → post absurde » du dataset v2 (voir [01b_dataset_v2.md](01b_dataset_v2.md)), en local et gratuitement, en 4 parties :

1. **structure** : posts valides, vides, doublons, distributions, équilibre ;
2. **diversité** : ouvertures, fins, tics de langage, vocabulaire, quasi-doublons ;
3. **fuite entre entraînement et test** : les faits de test ont-ils un quasi-jumeau dans l'entraînement, et le score du modèle v2 en est-il gonflé ?
4. **annotation humaine** : un kit pour faire noter 80 paires par deux personnes et mesurer leur accord.

## Ce qui a été fait

- **Code** : fonctions pures dans `src/dataset_quality.py` (testées dans `tests/test_dataset_quality.py`) et un script par partie dans `scripts/dataset_quality/`. On réutilise `keywords`, `keyword_overlap`, `opening_key` et `post_errors` de `src/absurd_generation.py`.
- **Aucun appel payant** : pas de Gemini, pas de Vertex AI, pas d'endpoint, pas de modèle d'embeddings. Seules dépendances ajoutées, dans le groupe dev : `scikit-learn` (TF-IDF, kappa de Cohen) et `openpyxl` (fichiers Excel).
- **Rien n'est modifié** : ni les données, ni la pipeline, ni le modèle.
- **Sorties** (non versionnées) : `data/processed/quality/` contient un JSON par partie, les CSV détaillés (paires les plus proches, fuites, tics) et le kit d'annotation.
- **Graine 42** partout (découpage, échantillons, ordre des lignes).

## Décisions

- **Diversité mesurée sur le corps du post**, sans le bloc final de hashtags, qui est presque identique d'un post à l'autre. Les hashtags sont étudiés à part.
- **Tics de langage** : les n-grammes de 3 à 5 mots sont classés par **fréquence documentaire** (part des posts qui les contiennent, pas nombre d'occurrences). On exclut ceux qui ne contiennent que des mots vides, et ceux qui viennent du fait lui-même. Les nombres sont remplacés par `N`, pour faire ressortir les gabarits : « 7:14 AM » et « 9:42 AM » deviennent tous les deux « N N am ». Un n-gramme est retiré s'il est inclus dans un n-gramme plus long présent dans au moins 90 % des mêmes posts (« a high stakes » derrière « a high stakes merger »).
- **Fins** : une fin est une **question** si la dernière phrase finit par « ? » (même suivie d'un emoji), un **appel à l'action** si elle commence par Drop, Comment, Share, Repost, Follow, Tag… ou contient 👇, et une **affirmation** sinon. La doc v2 annonçait 25 % de questions avec une règle plus stricte (le corps finit exactement par « ? » ou « 👇 ») : on retrouve 25,2 % avec cette règle.
- **Distinct-n comparé au dataset v1** (vrais posts LinkedIn) sur un échantillon de **même taille (1 498) et de même longueur** (pour chaque post v2, le post v1 restant le plus proche en nombre de mots), car le distinct-n baisse quand le corpus grandit.
- **Quasi-doublons** : deux mesures complémentaires. Le Jaccard sur les 5-grammes de mots repère les copier-coller. Le cosinus TF-IDF sur les mots repère les posts qui parlent de la même chose avec d'autres mots. On calcule les 1,1 million de paires, avec un produit de matrices creuses (quelques secondes).
- **Fuite** : on reproduit exactement le découpage de la pipeline (`pd.read_csv(..., usecols=["input", "output"]).dropna()`, `Dataset.from_pandas(df, preserve_index=False)`, `.train_test_split(test_size=0.1, seed=42)`). On vérifie ensuite que les 150 faits de test sont exactement ceux de `app/sample_posts.json` : c'est le cas.
- **Seuils de fuite** : un fait de test est **quasi-identique** si le cosinus TF-IDF sur caractères (3 à 5) vaut au moins 0,8 **ou** si le Jaccard sur `keywords()` vaut au moins 0,6. Il est **proche** si le cosinus est entre 0,6 et 0,8, et **nouveau** sinon. Les exemples de la partie 3 montrent ce qu'il y a juste au-dessus et juste en dessous de chaque seuil.
- **Annotation** : 80 paires, 5 par catégorie, et les structures équilibrées dans chaque catégorie (11 ou 12 par structure). La catégorie, la structure et le mécanisme sont cachés aux annotateurs. L'accord est mesuré avec le **kappa de Cohen pondéré quadratique** : sur une échelle de 1 à 5, un écart de 1 point compte beaucoup moins qu'un écart de 4.

## Comment relancer

```bash
uv sync                                                      # installe scikit-learn et openpyxl (groupe dev)
uv run python -m scripts.dataset_quality.run_all             # parties 1 à 4 (environ 15 s), résultats dans data/processed/quality/
uv run python -m scripts.dataset_quality.structure           # une partie seule (aussi : diversity, leakage, annotation_kit)
uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx   # après l'annotation
uv run pytest tests/test_dataset_quality.py                  # tests (annotations simulées, jamais écrites dans les vrais fichiers)
```

`run_all` ne réécrit jamais des fichiers d'annotation existants (`--force-annotation` pour les régénérer vides). Si `data/processed/absurd_pairs.csv` manque, le script s'arrête et donne la commande `gsutil cp` à lancer.

## Résultats

### Partie 1 · Structure

| | Valeur |
|---|---|
| Paires | **1 498** |
| Erreurs de `post_errors` (relancé sur tout le dataset) | **0**, aucune exception |
| Valeurs manquantes, chaînes vides | 0 |
| Doublons exacts (faits, posts, paires) | 0 |
| Doublons après normalisation (minuscules, sans ponctuation ni espaces) | 0 |
| Mots par post | **94** en moyenne (5e centile : 66, 95e centile : 124) |
| Hashtags par post | 3,02 : **98 % des posts en ont exactement 3**, les autres 4 |
| Posts avec au moins un emoji | **96,9 %** |
| `keyword_overlap` moyen (mots-clés du fait repris dans le post) | **72,1 %** |
| Posts sans aucun mot du fait | 0 % |
| Paires par catégorie (16) | 90 à 100 |
| Paires par structure (7) | 191 à 233 |
| Paires par mécanisme (8) | 164 à 204 |

Tous les chiffres de [01b_dataset_v2.md](01b_dataset_v2.md) sont retrouvés : 1 498 paires, 94 mots (66 à 124), 72 % de mots du fait repris, 0 % de posts sans mot du fait, 90 à 100 faits par catégorie, 191 à 233 posts par structure.

Équilibre par structure (le détail par catégorie et par mécanisme est dans `data/processed/quality/structure_balance_*.csv`) :

| Structure | Paires | `keyword_overlap` | Mots |
|---|---|---|---|
| CEO metaphor | 233 | 75,5 % | 96 |
| KPI case study | 232 | **65,5 %** | 93 |
| Crisis | 219 | **65,5 %** | 93 |
| Open letter | 214 | 70,5 % | 97 |
| Revelation | 209 | 76,4 % | 94 |
| Humble brag | 200 | 74,8 % | 94 |
| Numbered lessons | 191 | 78,1 % | 92 |

Les structures « étude de cas chiffrée » et « crise » reprennent moins de mots du fait : elles le reformulent en jargon (« two flattened corrugated assets » pour « two folded cardboard boxes »). Côté catégories, `keyword_overlap` va de 62 % (*small everyday wins*) à 80 % (*food and cooking*). Les longueurs sont homogènes : 88 à 99 mots en moyenne selon la catégorie.

### Partie 2 · Diversité

| | Valeur |
|---|---|
| Ouvertures différentes (3 premiers mots) | 925 sur 1 498 |
| Ouverture la plus fréquente | « 7:14 AM » : 2,5 % des posts |
| Gabarits d'ouverture (nombres remplacés par N) | **« N:N AM » 14,8 %**, **« N.N% of » 13,0 %**, « N:N PM » 4,7 % |
| Posts qui commencent par une heure | **19,4 %** |
| Posts qui contiennent une heure, n'importe où | **49,3 %** |
| Minutes des 766 heures citées | **« :14 » 44 %**, « :15 » 14 %, « :42 » 13 % |
| Décimales des 375 pourcentages à virgule | **« ,4 » 39 %** (99,4 %, 87,4 %…), « ,2 » 20 % |
| Fins | affirmation 40,1 %, question 31,9 %, appel à l'action 28,0 % |
| Dernières phrases différentes | 1 486 sur 1 498 (la plus fréquente : 0,2 %) |
| Hashtags différents | 644. Les plus fréquents : `#Disruption` 15,8 %, `#CrisisManagement` 10,8 %, `#Resilience` 10,3 % |
| Emojis les plus fréquents | 🚀 42 %, 📈 33 %, 📉 16 %, ⚡ 13 %, 💼 13 % |
| Distinct-1 / 2 / 3, corpus v2 | 0,070 / 0,538 / 0,839 |
| Distinct-1 / 2 / 3, vrais posts v1 (même taille, même longueur) | 0,093 / 0,559 / 0,867 |
| Distinct-1 / 2 / 3 moyen par post, v2 et v1 | 0,86 / 1,00 / 1,00 et 0,75 / 0,97 / 0,99 |
| Quasi-doublons entre posts | **0** paire au-dessus des seuils (Jaccard 5-grammes ≥ 0,5 : 0 ; cosinus ≥ 0,8 : 0) |
| Similarité maximale d'un post avec un autre | Jaccard : 0,011 en moyenne, 0,060 au plus. Cosinus : 0,16 en moyenne, 0,33 au plus |
| Quasi-doublons entre faits | **16 paires** de cosinus ≥ 0,8 (32 faits) et 11 de Jaccard ≥ 0,5 |

**Les 10 tics les plus fréquents** (part des posts qui les contiennent ; N = un nombre). 15 n-grammes dépassent le seuil d'alerte de 5 %.

| N-gramme | Posts | Exemple typique |
|---|---|---|
| N N am | **36,1 %** | « 7:14 AM » |
| at N N | **25,1 %** | « At 6:14 AM, I… » |
| at N N am | **17,0 %** | |
| repost this to | **15,0 %** | « Repost this to disrupt your… » |
| N N of | **13,7 %** | « 99.4% of executives… » |
| N N am i | **12,5 %** | « 6:14 AM. I… » |
| N N pm | **12,4 %** | « 2:14 PM » |
| at N N am i | **7,3 %** | |
| thank you for | **7,1 %** | lettres ouvertes |
| at N N pm | **6,7 %** | |

Les 5 suivants au-dessus de 5 % : « N N seconds » (6,4 %), « i didn't just » (5,9 %), « when was the last time (you) » (5,7 %), « by N N » (5,1 %).

**Les 5 paires de posts les plus proches** (cosinus TF-IDF) : ce sont des faits voisins racontés différemment, pas des copies.

| Cosinus | Post 1 | Post 2 |
|---|---|---|
| 0,33 | *True market disruptors aren't forged in comfort. 🥦 Last night, I roasted broccoli florets with olive oil in the oven.* | *400 degrees Fahrenheit. 🔥 I placed raw broccoli florets onto a cold metal baking sheet and slid them into the oven.* |
| 0,30 | *🍳 This morning at 6:15 AM, I scrambled two eggs in a heavy cast iron skillet.* | *6:14 AM. I cracked two brown eggs into the cast iron skillet on my stove.* |
| 0,30 | *True scale is defined by what you choose to discard. 📉 At 7:14 AM, I pulled the crumb tray from my toaster…* | *True organizational hygiene begins at the foundation. This morning, I pulled the crumb tray out from the bottom of my toaster.* |
| 0,29 | *I drained cooked spaghetti through a blue plastic colander tonight. 🍝* | *84.6% of middle managers fail at simple resource allocation. […] Dear $4.99 Plastic Colander, 🍝* |
| 0,28 | *At 6:45 AM, my five-pound dumbbell slipped and hit my gym towel with full force.* | *Gravity is the ultimate Chief Operating Officer. 💥 Today, I dropped a five-pound dumbbell onto the gym mat.* |

Les paires les plus proches au Jaccard (0,05 à 0,06) ne partagent que des formules : « Thank you for keeping me grounded », « 83.4% of executives… ».

**Faits quasi identiques dans le dataset** (cosinus TF-IDF sur les mots) : *I opened a can of black beans with a manual (can) opener* (0,98), *I drained cooked spaghetti through a plastic colander (in the sink)* (0,93), *I filled the (ceramic) water bowl for my cat this morning* (0,92), *I plugged in the USB cable correctly (into my computer) on (my/the) first try* (0,92), *I cleaned the lens of my digital camera with a (microfiber) cloth* (0,91). La consigne « pas de doublon » donnée à Gemini a évité les copies exactes, pas les reformulations.

**Lecture** : chaque post est unique, et le vocabulaire est presque aussi varié que celui de vrais posts LinkedIn (distinct-2 de 0,54 contre 0,56). La faiblesse est ailleurs : Gemini répète les mêmes **gabarits** d'un post à l'autre. Un post sur deux cite une heure, presque toujours « :14 », « :15 » ou « :42 ». Un sur sept ouvre sur une fausse statistique en « ,4 % ». 15 % finissent par « Repost this to… ». C'est exactement le tic « 6:14 AM. » du modèle v2 relevé dans la doc 01b : il vient des données.

### Partie 3 · Fuite entre entraînement et test

| | Valeur |
|---|---|
| Découpage reproduit | **1 348** entraînement, **150** test |
| Faits de test identiques à ceux de `app/sample_posts.json` | **oui**, les 150 |
| Faits de test **quasi-identiques** à un fait d'entraînement | **6** (4 %) |
| Faits de test **proches** | **8** (5,3 %) |
| Faits de test **nouveaux** | **136** (90,7 %) |
| Posts de test quasi identiques à un post d'entraînement | **0** (cosinus max 0,30, Jaccard 5-grammes max 0,04) |
| `keyword_overlap` du modèle v2, 150 faits de test | **81,7 %** |
| … sur les 136 faits nouveaux | **81,7 %** |
| … sur les 14 faits quasi-identiques ou proches | 81,0 % |

**Les 5 fuites les plus nettes**

| Cosinus | Jaccard | Fait de test | Fait d'entraînement |
|---|---|---|---|
| 0,90 | 0,71 | I plugged in the USB cable correctly on my first try. | I plugged in the USB cable correctly into my computer on the first try. |
| 0,87 | 0,80 | I filled the water bowl for my cat this morning. | I filled the ceramic water bowl for my cat this morning. |
| 0,79 | 0,64 | I noticed a traffic cone placed over a fire hydrant on Main Street. | I noticed a traffic cone placed over a fire hydrant on Maple Avenue. |
| 0,75 | 0,60 | I splashed soapy water onto my socks while doing the dishes. | I splashed tap water onto my socks while washing dishes. |
| 0,72 | 0,67 | I wiped muddy paw prints off the kitchen floor. | I wiped muddy paw prints off the linoleum hallway floor. |

Les 20 paires les plus proches sont dans `data/processed/quality/leakage_facts.csv`.

**Verdict** : **la fuite est faible et ne gonfle pas les résultats du v2.** 14 faits de test sur 150 (9 %) ont un quasi-jumeau dans l'entraînement. Sur ces 14 faits, le modèle reprend 81,0 % des mots du fait, contre 81,7 % sur les 136 faits nouveaux. **Les 82 % de la doc 01b restent valables** : le chiffre mesuré sur les seuls faits nouveaux est de 81,7 %. C'est logique : `keyword_overlap` mesure si le modèle reprend le fait qu'on lui donne, et ce fait est dans son prompt, qu'il ait vu un jumeau ou non à l'entraînement. Une fuite gonflerait surtout ROUGE et BLEU face au post de référence. Or aucun post de test ne ressemble à un post d'entraînement.

Deux limites :

- les mesures sont **lexicales** : une paraphrase avec d'autres mots passe sous les seuils (« I unscrewed the metal lid from a new jar of peanut butter » / « I opened a new jar of peanut butter », cosinus 0,59, classé « nouveau »). Les 14 faits sont donc un minimum ;
- l'exemple mis en avant dans la doc 01b (« I squeezed the exact last drop of toothpaste onto my brush ») a un fait proche à l'entraînement (« I squeezed the last bit of toothpaste onto my brush for tonight », cosinus 0,66).

**Justification des seuils** : 3 paires juste au-dessus et 3 juste en dessous de chaque seuil.

| Seuil | Côté | Score | Fait de test | Fait d'entraînement le plus proche |
|---|---|---|---|---|
| cosinus 0,8 | au-dessus | 0,90 | I plugged in the USB cable correctly on my first try. | I plugged in the USB cable correctly into my computer on the first try. |
| | au-dessus | 0,87 | I filled the water bowl for my cat this morning. | I filled the ceramic water bowl for my cat this morning. |
| | en dessous | 0,79 | I noticed a traffic cone placed over a fire hydrant on Main Street. | … on Maple Avenue. |
| | en dessous | 0,76 | I loaded three dirty plates into the bottom rack of the dishwasher. | I loaded three ceramic plates into the dishwasher. |
| | en dessous | 0,75 | I splashed soapy water onto my socks while doing the dishes. | I splashed tap water onto my socks while washing dishes. |
| cosinus 0,6 | au-dessus | 0,64 | I ejected my thumb drive from the desktop computer. | I ejected the flash drive from the side port of my computer. |
| | au-dessus | 0,64 | I defrosted chicken breasts on the kitchen counter. | I defrosted two chicken breasts on a ceramic plate in the microwave. |
| | au-dessus | 0,65 | My cotton socks got soaked while crossing the lawn this morning. | My cotton socks got soaked through from the morning dew on the lawn. |
| | en dessous | 0,59 | I unscrewed the metal lid from a new jar of peanut butter. | I opened a new jar of peanut butter. |
| | en dessous | 0,58 | I bought a paper metro ticket from the vending machine. | I bought a cold bottle of water from the station vending machine. |
| | en dessous | 0,58 | I shut the blinds in meeting room B to block the glare. | I closed the bedroom blinds to block the midday glare. |
| Jaccard 0,6 | au-dessus | 0,60 | I splashed soapy water onto my socks while doing the dishes. | I splashed tap water onto my socks while washing dishes. |
| | au-dessus | 0,60 | I saw a pair of yellow swim goggles hanging from a parking meter. | … from a spruce branch. |
| | au-dessus | 0,64 | I noticed a traffic cone placed over a fire hydrant on Main Street. | … on Maple Avenue. |
| | en dessous | 0,57 | I bumped my forehead on the open kitchen cabinet door. | I bumped my elbow on the kitchen cabinet door. |
| | en dessous | 0,57 | I squeezed the exact last drop of toothpaste onto my brush. | I squeezed the last bit of toothpaste onto my brush for tonight. |
| | en dessous | 0,56 | I loaded three dirty plates into the bottom rack of the dishwasher. | I loaded three ceramic plates into the dishwasher. |

Au-dessus de 0,8 en cosinus, c'est la même phrase avec un mot ajouté. Entre 0,75 et 0,8, la phrase est encore la même à un détail près (rue, type d'eau) : le Jaccard à 0,6 les rattrape (cône, chaussettes). Entre 0,6 et 0,75, c'est la même situation racontée autrement : « proche » est le bon mot. Sous 0,6, le geste est différent (un ticket et une bouteille d'eau au même distributeur), sauf pour quelques paraphrases (le pot de beurre de cacahuète), que seule une mesure sémantique attraperait.

### Partie 4 · Annotation humaine

Le kit est prêt dans `data/processed/quality/` :

- `annotation_A.xlsx` et `annotation_B.xlsx` : 80 paires identiques, dans un ordre mélangé, avec des listes déroulantes (1 à 5 pour les 5 critères, 0/1 pour `a_exclure`) et l'en-tête figé. Les colonnes `category`, `structure` et `mechanism` sont absentes ;
- `annotation_key.csv` : la catégorie, la structure et le mécanisme de chaque `id`, pour l'analyse ;
- la grille : [annotation_guide.md](annotation_guide.md). Pour chaque critère, elle décrit les notes 1, 3 et 5 et donne des exemples réels. Consigne : annoter seul, environ 45 secondes par post.

Échantillon : 5 paires par catégorie (16 catégories), 11 ou 12 par structure (7 structures), 4 à 16 par mécanisme (8 mécanismes, non stratifiés).

Une fois les deux fichiers remplis :

```bash
uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx
```

À remplir après l'annotation :

| Critère | Moyenne A | Moyenne B | Kappa (pondéré quadratique) | Interprétation |
|---|---|---|---|---|
| Pertinence | | | | |
| Humour absurde | | | | |
| Sérieux total | | | | |
| Cohérence | | | | |
| Style LinkedIn | | | | |
| À exclure (kappa simple) | | | | |

Échelle de Landis et Koch : moins de 0,2 faible, 0,2 à 0,4 passable, 0,4 à 0,6 modéré, 0,6 à 0,8 substantiel, plus de 0,8 presque parfait.

### Conclusion

- **Forces** : le dataset est propre et cohérent avec sa doc : 0 erreur, 0 doublon, 0 post sans mot du fait. Les 16 catégories et 7 structures sont équilibrées, et les posts collent au fait (72 %). Chaque post est unique (aucune paire au-dessus des seuils de quasi-doublon). Le vocabulaire est presque aussi varié que celui de vrais posts LinkedIn de même longueur.
- **Faiblesse principale, les tics de Gemini** : une heure dans 49 % des posts (dont 44 % en « :14 »), des pourcentages en « ,4 », 15 % de fins en « Repost this to… », et 98 % des posts avec exactement 3 hashtags. Le modèle v2 a hérité au moins du tic de l'heure.
- **Faiblesse secondaire, des faits reformulés** : 16 paires de faits quasi identiques dans le dataset, dont 6 traversent le découpage entraînement / test. L'effet sur les résultats du v2 est nul (81,7 % sur les faits nouveaux), mais l'évaluation serait plus propre sans ces paires.
- **Ce qu'on ferait en regénérant** :
  1. dédoublonner les faits par similarité (cosinus TF-IDF sur caractères ≥ 0,8), avant de générer les posts ;
  2. plafonner les gabarits : une heure dans 10 % des posts au plus, avec des minutes tirées au hasard ; pas plus de 5 % de pourcentages à virgule ; varier les appels à l'action ;
  3. tirer le nombre de hashtags (2 à 4) comme les autres dimensions de style ;
  4. corriger la coquille « Repaste » (5 posts) ;
  5. découper entraînement et test par groupes de faits proches, pour qu'aucun jumeau ne soit des deux côtés.
- **À confirmer par l'annotation humaine** : ces mesures automatiques ne disent rien de l'humour ni de la cohérence. Les 80 posts annotés diront si le ton du brief est tenu.
