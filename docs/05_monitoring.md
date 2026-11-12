# 05 · Monitoring (session 5)

> Statut : **branché sur Langfuse Cloud et vérifié en mode démo** (12 novembre) : 2 générations, 1 phrase refusée et leurs scores (`hype`, `copied`, `remixed`) sont bien arrivés dans l'environnement `mock`. Reste la démo sur l'endpoint. Chaque génération de l'app (page et chat) est tracée dans Langfuse avec son fait, son post, sa latence, son interface, son mode et un score. Les retours implicites (post copié, post « remixé ») et les entrées refusées sont aussi suivis. Sans clés Langfuse, le monitoring est coupé et l'app fonctionne comme avant.

## Objectif

Suivre l'app en production pendant la démo, comme dans le cours : qui génère quoi, combien de temps ça prend, ce qui échoue, et si les posts plaisent.

## Ce qui a été fait

- **`app/monitoring.py`** : une seule couche autour de `generation.generate`, utilisée par la page (`app/server.py`) et par le chat (`app/main.py`). SDK `langfuse` 5.x (OpenTelemetry), Langfuse Cloud.
- **Ce qui part dans Langfuse, pour chaque génération** :

  | Élément | Contenu |
  |---|---|
  | Trace `linkedin-post` | session (une visite de la page, ou une conversation du chat), tags `page` ou `chat` et `endpoint`, `mock` ou `echo` |
  | Observation `phi3-v2` (type *generation*) | entrée (le fait), sortie (le post), modèle `linkedinifier-phi3-v2`, paramètres de décodage (`max_new_tokens` 350, `temperature` 0,7, `top_p` 0,9), latence, nombre de mots et de hashtags, fait affiché (mode démo) |
  | Erreur | niveau `ERROR` et message (endpoint injoignable, erreur HTTP) |
  | Score `hype` | 0 à 100, la jauge « Basic → Visionary » de l'app |
  | Score `remixed` | l'utilisateur a demandé une autre version : retour négatif implicite |
  | Score `copied` | l'utilisateur a copié le post : retour positif implicite |
  | Observation `rejected-input` (type *guardrail*, niveau `WARNING`) | phrase vide ou de plus de 30 mots, refusée sans appeler le modèle |

- **Environnements séparés** : l'environnement Langfuse est le mode de l'app (`endpoint`, `mock` ou `echo`). Les essais gratuits ne se mélangent pas avec la vraie démo.
- **Tests** (`tests/test_monitoring.py`) : avec un faux client Langfuse, rien n'est envoyé. Ils vérifient le contenu des traces, les erreurs, les scores, le refus des retours inconnus et le fonctionnement sans clés. Les tests de l'app coupent le monitoring.
- **Robustesse vérifiée** : si Langfuse est injoignable, le post est quand même généré et affiché. Le SDK envoie en arrière-plan et ne bloque pas la réponse.

## Décisions

- **Langfuse Cloud, plan Hobby gratuit** : 50 000 unités par mois, sans carte bancaire, 30 jours d'historique, 2 utilisateurs. Une génération coûte environ 4 unités (trace, observation, 1 ou 2 scores), soit environ 12 000 générations par mois. Pas de serveur Langfuse à héberger, donc rien de plus à payer sur GCP.
- **Région Europe** (`https://cloud.langfuse.com`), comme le projet GCP (`europe-west2`).
- **Retours implicites plutôt qu'un bouton 👍/👎** : l'interface reste minimaliste. Copier le post est le meilleur signal qu'il plaît, en redemander un autre le meilleur signal qu'il ne plaît pas.
- **Pas de coût par génération** : le modèle tourne sur notre endpoint, facturé à l'heure (environ 0,84 $/h) et non au token. Le coût se lit dans la facturation GCP, pas dans Langfuse.
- **Le texte tapé est envoyé à Langfuse.** Pour une démo de cours, c'est acceptable. Une mention pourrait être ajoutée sur la page si l'app était ouverte au public.

## Comment relancer

1. Créer un compte sur [cloud.langfuse.com](https://cloud.langfuse.com) (région EU, gratuit), une organisation et un projet `linkedout-loud`.
2. *Settings → API Keys → Create new API keys*, puis copier les clés dans `.env` (modèle dans `.env.example`) :
   ```bash
   LANGFUSE_PUBLIC_KEY="pk-lf-..."
   LANGFUSE_SECRET_KEY="sk-lf-..."
   LANGFUSE_BASE_URL="https://cloud.langfuse.com"
   ```
3. Essai gratuit, sans endpoint (environnement `mock` dans Langfuse) :
   ```bash
   MOCK_MODE=1 uv run uvicorn app.server:app --reload
   ```
   Générer quelques posts, en copier un, en remixer un, taper une phrase trop longue, puis ouvrir *Tracing* dans Langfuse.
4. Pendant la démo (environnement `endpoint`) : déployer l'endpoint, lancer `uv run uvicorn app.server:app`, puis **supprimer l'endpoint juste après** (voir [04_deployment_app.md](04_deployment_app.md)).

## À regarder dans Langfuse

- **Tracing → Traces** : chaque post, avec son fait et son score. Filtrer par tag (`page`, `chat`) ou par environnement.
- **Latence** : durée de l'observation `phi3-v2`. Sur l'endpoint, on attend 10 à 20 s ; au-delà, l'endpoint est surchargé ou la machine a redémarré.
- **Erreurs** : filtrer par niveau `ERROR`.
- **Scores** : moyenne de `hype`, part des posts `copied` et `remixed`. Un taux de remix élevé sur un type de fait montre où le modèle déçoit.
- **Sessions** : l'enchaînement des posts d'une même visite.

## Résultats

À compléter après la démo : nombre de posts, latence médiane, taux d'erreur, part de posts copiés et remixés, captures du tableau de bord.
