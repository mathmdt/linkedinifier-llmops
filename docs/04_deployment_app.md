# 04 · Déploiement et application (session 4)

> Statut : **terminé**. Le modèle est enregistré, déployé sur un endpoint T4 et appelable depuis l'app Chainlit. Chaque post est généré en 10 à 20 secondes.

## Objectif

Rendre le modèle fine-tuné utilisable :

1. l'enregistrer dans le Model Registry de Vertex AI ;
2. le servir depuis un endpoint sur GPU ;
3. l'appeler depuis une app web Chainlit : on tape un fait banal et on reçoit un post LinkedIn.

## Ce qui a été fait

- **Handler** (`src/handler.py`), repris du cours. Le conteneur Hugging Face préconstruit de Vertex AI le trouve à côté des poids du modèle et l'utilise pour répondre aux requêtes. Les adaptations au LinkedIn-ifier :
  - même décodage que l'étape de prédiction évaluée en session 3 : arrêt sur `<|end|>`, temperature 0.7, top_p 0.9, 400 tokens maximum, pas de `repetition_penalty` ;
  - nettoyage des hashtags (`clean_hashtags`) avant de renvoyer le post. La réponse contient aussi la sortie brute (`raw_output`) pour le débogage.
- **Enregistrement** (`scripts/register_model_with_custom_handler.py`) : copie `handler.py` dans le dossier du modèle sur GCS, puis enregistre ce dossier dans le Model Registry sous le nom `linkedinifier-phi3`. L'option `--parent-model` crée une nouvelle version d'un modèle existant.
- **Déploiement** (`scripts/deploy_endpoint.py`) : crée l'endpoint `linkedinifier-endpoint` et y déploie la dernière version du modèle. `--delete` retire le modèle de l'endpoint et supprime l'endpoint. Le cours passe par la console pour cette étape ; un script la rend reproductible.
- **App Chainlit** (`app/main.py` et `app/endpoint_client.py`). `ECHO_MODE=1` permet de tester l'interface sans endpoint. Le client refait une tentative si l'endpoint coupe la connexion sans répondre, ce qui arrive de temps en temps.
- **Tests** (`tests/test_serving.py`) : lecture de la réponse de l'endpoint et découpage des URI GCS. `tests/test_post_processing.py` vérifie que la copie de `clean_hashtags` dans le handler reste identique à celle de `src/`.

## Décisions

- **Le conteneur Hugging Face préconstruit** (`huggingface-pytorch-inference-cu121.2-3.transformers.4-46`) plutôt qu'une image Docker maison. Il a la même version de transformers (4.46) que le fine-tuning, et il suffit d'y ajouter un `handler.py`.
- **Machine `n1-standard-8` avec un GPU T4.** Le modèle fusionné en fp16 (environ 7,6 Go) tient dans les 16 Go du T4. C'est aussi le seul GPU avec du quota de serving dans une région européenne pour ce projet. Le coût est d'environ **0,84 $ par heure** (n1-standard-8 à environ 0,44 $/h et T4 à environ 0,40 $/h) **dès qu'un modèle est déployé**, même sans requête : il faut supprimer l'endpoint juste après chaque démo. C'est une estimation à partir des tarifs publics, à vérifier dans la facturation GCP.
- **Le handler applique lui-même le template de chat** (instance `{"message": ...}`) : le client n'a pas besoin de connaître le format de Phi-3.
- **Authentification du client par les Application Default Credentials** (`AuthorizedSession`), au lieu de `gcloud auth print-access-token` comme dans le cours. L'app n'a ainsi pas besoin du CLI gcloud, et elle facture le bon projet de quota (`src/gcp_auth.py`).
- **Une seule réplique, sans autoscaling** : l'app sert à la démo du cours.

## Comment relancer

```bash
# 1. Enregistrer le modèle produit par la pipeline (URI de l'artefact `model` de l'étape fine-tuning)
uv run python -m scripts.register_model_with_custom_handler --model-uri gs://.../fine-tuning-component_<id>/model

# 2. Déployer (15 à 30 min), puis recopier dans .env la ligne GCP_ENDPOINT_ID affichée
uv run python -m scripts.deploy_endpoint

# 3. Lancer l'app sur http://localhost:8000
uv run chainlit run app/main.py -w
ECHO_MODE=1 uv run chainlit run app/main.py -w   # sans endpoint

# 4. Après la démo : supprimer l'endpoint, qui est facturé à l'heure
uv run python -m scripts.deploy_endpoint --delete
```

## Résultats

| | Valeur |
|---|---|
| Modèle | `linkedinifier-phi3` version 1 (`projects/123905721265/locations/europe-west2/models/712133890101215232`) |
| Artefact | modèle du run `linkedinifier-training-pipeline-20261109100326` |
| Endpoint | `linkedinifier-endpoint` (`projects/123905721265/locations/europe-west2/endpoints/2154737126208438272`), `n1-standard-8` avec un T4, supprimé le 9 novembre après les tests |
| Déploiement | environ 20 min |
| Temps de réponse | 10 à 20 s par post |

Exemples de réponses de l'endpoint :

> **Fait** : The coffee machine at my office has been broken since Monday.
>
> **Post** : How does this impact the culture of your office? What does it say about your leadership? How will it impact the productivity of your team? It's not about the coffee. It's about the leadership. #management #leadership #culture #workplace

> **Fait** : My colleague brought croissants to the meeting.
>
> **Post** : One of the greatest lessons I've learned from my boss is that you can never underestimate the power of small things. […]

Les limites sont celles du modèle (voir `docs/03_fine_tuning_evaluation.md`) : le post s'éloigne parfois du fait de départ, et certaines sorties tournent en boucle (« I learned that we need to be open to… ») jusqu'à atteindre la limite de 400 tokens.

## Correctifs de sortie

Les premiers tests de l'app ont montré deux défauts :
- **des boucles** : 29 % des posts de test répètent la même ouverture de phrase au moins 4 fois, et 23 % sont coupés en pleine phrase par la limite de tokens ;
- **le format** : un seul bloc de texte, sans accroche ni sauts de ligne, alors que les posts du dataset Kaggle ont perdu leurs retours à la ligne.

Contrainte : pas de réentraînement, pour rester dans le budget. Tout se corrige au décodage ou après la génération.

### Décisions

- **Limites d'entrée.**
  - Un fait dépasse 30 mots ou 200 caractères : l'app n'appelle pas l'endpoint et redemande une phrase courte. Les faits d'entraînement font au plus 19 mots.
  - Le handler refait le même contrôle et renvoie `{"response": "", "error": "input_too_long"}`, sans générer.
- **Limite de sortie.**
  - 350 tokens par défaut, au lieu de 400 : les vrais posts font environ 170 tokens en moyenne, 355 au 99e centile.
  - Le handler **plafonne** la valeur demandée par le client (`min(valeur, 350)`), pour qu'un client ne puisse pas faire exploser le temps de génération.
- **Anti-boucle au décodage** (`GeneratedOnlyRepetitionPenalty`, dans `src/generation.py`).
  - La pénalité de répétition, de 1,1, ne s'applique qu'aux tokens **générés**. Le prompt n'est pas concerné.
  - `<|end|>`, `<|endoftext|>` et le saut de ligne ne sont jamais pénalisés, pour que le modèle puisse toujours s'arrêter.
  - Le `repetition_penalty` classique de transformers reste interdit : il empêchait le modèle de s'arrêter (voir `docs/03_fine_tuning_evaluation.md`).
  - Ce réglage est utilisé par le handler et par l'étape de prédiction de la pipeline. Il n'a **pas encore été mesuré**, car il faut une nouvelle génération pour ça.
- **Post-traitement** (`postprocess_post`, dans `src/post_processing.py`), en 4 étapes :
  1. `truncate_repetitions` coupe le texte avant la première phrase qui lance une boucle. Trois cas déclenchent la coupe :
     - la même ouverture de 4 mots revient pour la 3e fois ;
     - la même ouverture de 3 mots revient pour la 4e fois (« I had to make / ask / admit… ») ;
     - une phrase répète mot pour mot une phrase précédente.

     La règle des 4 mots seule laissait passer 6 % de boucles, où seul le 4e mot change. Une anaphore à 3 reprises reste permise : c'est un classique de LinkedIn.
  2. `trim_incomplete_sentence` retire la dernière phrase si elle a été coupée par la limite de tokens. Elle retire aussi un « # » orphelin en fin de texte.
  3. `clean_hashtags` (inchangé) : suppression des doublons, 5 hashtags au maximum en fin de post.
  4. `format_linkedin` met en page, sans changer les mots et sans ajouter d'emoji :
     - la première phrase sert d'accroche ;
     - le reste est découpé en paragraphes de 1 à 2 phrases, séparés par une ligne vide (le Markdown de Chainlit fusionne les sauts de ligne simples) ;
     - les énumérations deviennent des puces `• `, à partir de 2 éléments consécutifs ;
     - les hashtags passent sur une dernière ligne.

     La fonction est idempotente.
- **Une seule source pour le code partagé.** Le handler et les composants de la pipeline doivent rester autonomes. Ils gardent donc une copie du post-traitement, du `LogitsProcessor` et des limites, et des tests vérifient que ces copies restent identiques à `src/`.
- **La même chaîne partout.** L'évaluation de la pipeline applique `postprocess_post`, comme le handler : les métriques mesurent ce que voit l'utilisateur.

### Mesure avant / après

`scripts/evaluate_postprocessing.py` applique le post-traitement aux 100 prédictions déjà générées du run `linkedinifier-training-pipeline-20261109132533`, en lecture seule et sans nouvelle génération. Le script est gratuit. Il ne mesure pas l'anti-boucle au décodage.

| | Avant | Après | Vrais posts |
|---|---|---|---|
| Posts en boucle (même ouverture ≥ 4 fois) | 29 % | **0 %** | 0 % |
| Posts coupés en pleine phrase | 23 % | **1 %** | 1 % |
| Longueur moyenne | 999 car. | **477 car.** | 690 car. |
| Posts vides ou de moins de 150 car. | 2 % | **7 %** | 0 % |
| Posts avec hashtag | 70 % | **62 %** | 79 % |
| Hashtags par post | 19,0 | **3,1** | 4,1 |
| Posts avec emoji | 26 % | **23 %** | 28 % |
| Posts avec un saut de paragraphe | 0 % | **94 %** | 0 % |
| Posts avec puces | 0 % | **3 %** | 0 % |

Comment lire ce tableau :
- **Le 0 % de boucles est en partie mécanique** : la mesure (ouverture de 3 mots, au moins 4 fois) correspond à l'une des règles de coupe.
- **Les posts sont plus courts que les vrais**, puisque les boucles sont coupées au lieu d'être remplacées par du contenu. Seul un nouveau run, qui mesurerait l'anti-boucle au décodage, dira si le modèle écrit plus quand il ne boucle plus.
- **Les 7 % de posts courts sont surtout des sorties du modèle qui ne contiennent que des hashtags**, déjà présentes avant le post-traitement.
- **Un peu de hashtags et d'emojis disparaissent** : ils se trouvaient dans la partie coupée d'une boucle. Aucun emoji n'est ajouté.

Exemple : le fait « I ran into an old coworker at a conference today. » donnait 40 répétitions de « You have to be a speaker. ». Le post devient :

```text
I've been saying this for years, but the truth is, networking isn't about collecting business cards.

It's about building relationships. You can't do it overnight.

You can't do it without intentionality. You have to invest time and energy.

You have to take action. You have to be consistent.
```

```bash
uv run python -m scripts.evaluate_postprocessing   # gratuit : tableau + 3 exemples dans data/processed/postprocessing_examples.md
```

## Chat Chainlit

L'app Chainlit s'appelait d'abord **ThinkedIn** ; elle a pris le nom **LinkedOut Loud** avec la page de démo (voir plus bas). Elle reprend la direction artistique de LinkedIn : fond gris clair, cartes blanches, bleu `#0a66c2`, police système, boutons « pilule ». Le mode sombre est géré aussi.

- **Thème** : `public/theme.json` (palette clair et sombre) et `public/style.css` (zone de saisie, suggestions, bulle bleue pour le fait de l'utilisateur).
- **Carte de post** : composant React `public/elements/PostCard.jsx`, alimenté par `app/presentation.py`. Elle contient :
  - un en-tête d'auteur avec un titre de profil absurde (« Thought Leader in Thinking | 500+ connections ») ;
  - le texte, replié après 3 paragraphes avec « …more » ;
  - les hashtags en bleu ;
  - une jauge de « thought-leadership » (pour l'humour, calculée à partir du vocabulaire, des hashtags et des emojis du post) ;
  - des réactions et commentaires fictifs, mais stables pour un même post ;
  - un bouton **Copy post** et un bouton **Another version**, qui relance la génération.
- **Accueil** : logo, 4 faits suggérés cliquables, et un champ de saisie qui invite à « commencer un post ». L'envoi de fichiers est désactivé.
- **Mode démo `MOCK_MODE=1`**, gratuit et sans endpoint. Il affiche les vrais posts écrits par le modèle v2 sur les 150 faits de son jeu de test (`app/sample_posts.json`, après post-traitement) :
  - l'app choisit le fait de test qui partage le plus de mots avec le fait tapé, puis affiche ce fait et son post ;
  - si ce n'est pas le fait tapé, une note l'indique au-dessus de la carte ;
  - les boutons de démarrage proposent des faits du jeu de test.

  C'est une façon de tester le modèle v2 avant de payer un endpoint, mais seulement sur ces 150 faits.
- **Identité visuelle propre** : wordmark « Linked**Out** Loud » (le « Out » dans un cartouche bleu penché, « Loud » en italique), sans reprendre le logo de LinkedIn, qui est une marque déposée. Une mention en bas de page précise qu'il s'agit d'une parodie, sans lien avec LinkedIn.

```bash
MOCK_MODE=1 uv run chainlit run app/main.py -w   # interface seule, gratuit
```

## Page LinkedOut Loud

Une page de traduction pour la démo, sur ordinateur, dans l'esprit de Google Traduction : à gauche la phrase banale, à droite le post LinkedIn. Elle reprend la matière de la maquette « LinkedOut Loud » (panneau bleu translucide, boutons en relief, polices Inter Tight et Instrument Serif), en version minimaliste : pas de textes décoratifs, pas de sections sous l'écran. En fond, un collage animé de petites silhouettes en trame de points bleue (l'auteur du post) ; les boutons jaunes ont une texture de plastique froissé. Le chat Chainlit reste disponible sur `/chat`.

- **Serveur** (`app/server.py`) : FastAPI sert la page (`public/home/`), une petite API et le chat Chainlit monté sur `/chat` (`mount_chainlit`). Un seul processus, une seule commande.
  - `GET /api/config` : mode (endpoint, mock, echo), faits d'exemple et un vrai post du v2 affiché au chargement.
  - `POST /api/generate` : même validation que le chat (30 mots, 200 caractères, sinon 422 sans appeler le modèle), puis génération.
- **Code commun** (`app/generation.py`) : les modes, la validation et l'appel à l'endpoint, partagés par la page et le chat. `app/main.py` ne contient plus que l'interface Chainlit.
- **Panneau de gauche** : grand champ de saisie, compteur de mots, bouton **Translate** (ou Entrée), 4 faits d'exemple cliquables. La maquette proposait 4 tons (« Level of delusion ») ; le modèle n'en a qu'un, ils sont donc remplacés par ces exemples.
- **Panneau de droite** : le post sous forme de carte LinkedIn (titre de profil absurde, texte, hashtags, réactions fictives) et une jauge **Basic → Visionary**, le score de `presentation.py`. **Remix ↻** relance la génération sur la même phrase (désactivé en mode démo, où le post serait identique). **Copy & post on LinkedIn** copie le post puis ouvre la fenêtre de nouveau post de LinkedIn (`/sharing/compose`) : on colle le texte, rien n'est publié automatiquement.
- **États** : message si la phrase est vide ou trop longue, carte en attente pendant la génération (10 à 20 s sur l'endpoint), erreur affichée dans la carte, note « Demo mode » quand le post vient du fait de test le plus proche.
- **Pensée pour un écran d'ordinateur** (1 100 px de large au minimum), pas pour le téléphone.
- **Parodie** : le wordmark « Linked**Out** Loud » détourne le nom, sans reprendre le logo de LinkedIn. La mention « Independent project, not affiliated with LinkedIn » est en bas de page.

```bash
MOCK_MODE=1 uv run uvicorn app.server:app --reload   # page + chat, gratuit
uv run uvicorn app.server:app --reload               # avec l'endpoint (GCP_ENDPOINT_ID dans .env)
```

## Checklist après la démo

1. Supprimer l'endpoint : `uv run python -m scripts.deploy_endpoint --delete`.
2. Vérifier qu'il ne reste **aucun modèle déployé** : `gcloud ai endpoints list --region=europe-west2 --project=agentics-workflows-510809`. `linkedinifier-endpoint` ne doit plus apparaître. Ne pas toucher aux endpoints des autres groupes : le projet est partagé.
3. Contrôler la facturation : console GCP → Facturation → Rapports, filtré sur le service Vertex AI.
