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
- **Machine `n1-standard-8` avec un GPU T4.** Le modèle fusionné en fp16 (environ 7,6 Go) tient dans les 16 Go du T4. C'est aussi le seul GPU avec du quota de serving dans une région européenne pour ce projet. Le coût est d'environ 0,50 $ par heure **tant que l'endpoint existe**, même sans requête : il faut le supprimer après chaque démo.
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
| Endpoint | `linkedinifier-endpoint` (`projects/123905721265/locations/europe-west2/endpoints/2154737126208438272`), `n1-standard-8` avec un T4 |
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
