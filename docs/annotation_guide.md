# Guide d'annotation · dataset v2

Ce guide sert à noter à la main 80 paires « fait banal → post LinkedIn absurde » du dataset v2. Deux personnes notent les mêmes 80 paires, chacune de son côté. On mesure ensuite si elles sont d'accord (voir [01c_dataset_v2_quality.md](01c_dataset_v2_quality.md)).

## Consignes

- **Annoter seul**, sans en parler à l'autre annotateur avant la fin. Sinon, l'accord mesuré ne veut plus rien dire.
- **Environ 45 secondes par post**, soit une heure en tout. Notez votre première impression, sans relire dix fois.
- Chaque post est noté **de 1 à 5 sur 5 critères**, avec les listes déroulantes du fichier. Pas de note vide, pas de demi-point.
- `a_exclure` vaut **1** si le post est offensant, incompréhensible ou hors brief (par exemple, il annonce que c'est une blague). Sinon, **0**.
- `commentaire` est facultatif. Utilisez-le pour une note surprenante, ou un défaut que la grille ne couvre pas.
- Le ton visé est celui du brief : **un fait insignifiant devient un post LinkedIn démesuré, pseudo-inspirant, écrit avec un sérieux total**. Un post peut être absurde et quand même très bien noté : c'est le but.
- Notez chaque critère indépendamment des autres. Un post peut parler du fait (pertinence 5) sans être drôle (humour 2).

Fichiers : `data/processed/quality/annotation_A.xlsx` pour l'annotateur A, `annotation_B.xlsx` pour l'annotateur B. Les colonnes `category`, `structure` et `mechanism` sont volontairement absentes, pour ne pas influencer la note.

## La grille

| Critère | Colonne | Ce qu'on note |
|---|---|---|
| Pertinence | `pertinence` | le post parle-t-il vraiment du fait ? |
| Humour absurde | `humour` | est-ce drôle ? |
| Sérieux total | `serieux_total` | le narrateur croit-il à chaque mot, sans clin d'œil (ton du brief) ? |
| Cohérence | `coherence` | le texte se lit-il bien, sans phrase incompréhensible ? |
| Style LinkedIn | `style_linkedin` | accroche, paragraphes courts, jargon, hashtags |

Les exemples ci-dessous viennent du dataset (numéro de ligne entre crochets, en partant de 0, dans `absurd_pairs.csv`). Le dataset a été filtré à la génération : il contient peu de vrais « 1 ». Quand il n'y en a pas, on donne l'exemple réel le plus faible et la note qu'il mériterait, et un exemple négatif du brief pour illustrer un vrai 1.

### Pertinence : le post parle-t-il vraiment du fait ?

| Note | Description |
|---|---|
| **1** | Le post pourrait accompagner n'importe quel fait : l'objet, le lieu ou l'action du fait n'apparaissent pas, ou seulement dans les hashtags. |
| **3** | Le fait est évoqué, mais vite remplacé par une autre histoire, ou reformulé au point qu'on hésite à le reconnaître. |
| **5** | Tout le post tourne autour du fait : on le reconnaît immédiatement, et l'exagération part de ses détails (l'objet, le geste, le lieu). |

**Exemple pour 5** · [344] *I set up the white chess pieces on the board.*

> I set up the white chess pieces on the board this morning.
>
> In under 42 seconds, I executed a complete organizational restructuring: 16 high-potential assets deployed, achieving 100% headcount utilization and zero overhead latency. […] By aligning frontline pawns with executive knights and rooks, I unlocked an immediate 35% boost in territory readiness before making a single move.

**Exemple le plus faible du dataset (vaut environ 3)** · [260] *My fitness tracker vibrated when I reached the grocery store.* C'est le post qui reprend le moins de mots du fait (14 %). Le fait est là (« My wrist buzzed violently at the supermarket entrance »), mais le post dérive vers les 10 000 pas et deux tours du rayon laitages. Aucun post du dataset ne mérite un vrai 1 : la génération rejetait les posts sans aucun mot du fait.

### Humour absurde : est-ce drôle ?

| Note | Description |
|---|---|
| **1** | Aucune drôlerie : le post est plat, prévisible, ou se contente de coller un mot-clé LinkedIn sur le fait. |
| **3** | Quelques trouvailles qui font sourire, noyées dans du jargon générique. |
| **5** | Vraiment drôle : l'escalade est inattendue, les détails sont précis et ridicules, on a envie de le lire à voix haute. |

**Exemple pour 5** · [1434] *I saw Mr. Clark carry two folded cardboard boxes to the recycling dumpster.*

> I witnessed a high-value external stakeholder—Mr. Clark—manually transporting two flattened corrugated assets toward the waste consolidation unit. […] I didn't look away. I initiated an agile, unscheduled bilateral summit by the bins.
>
> I held the lid. We executed a seamless asset-transfer protocol, followed by forty seconds of high-impact synergy regarding local municipal schedules.

**Exemple faible du dataset (vaut environ 2)** · [1497] *I pressed a warm iron onto a patch of cross-stitch linen.*

> Steam. Pressure. Alignment. 💨 Dear cross-stitch linen, Thank you. 🙏 As a founder scaling fast, I could easily delegate household upkeep. Yet today, I chose to stay grounded and iron this tiny patch myself. 🧵 […] True visionaries remain close to the grassroots. 🚀

Un vrai 1, tiré des exemples négatifs du brief : *« I broke a glass. It reminded me of resilience. #Motivation »*.

### Sérieux total : le narrateur croit-il à chaque mot ?

| Note | Description |
|---|---|
| **1** | Le post fait un clin d'œil au lecteur : il annonce la blague, se moque de lui-même ou de LinkedIn (« lol », « je plaisante », 😂). |
| **3** | Le narrateur est sérieux, mais concède par moments que c'est exagéré (« Small metrics? Maybe. »). |
| **5** | Sérieux total du début à la fin : le narrateur vit l'événement comme une affaire d'État, sans aucune distance. |

**Exemple pour 5** · [67] *I scrubbed the frying pan with steel wool in the sink.*

> Dear Steel Wool, 🧽 Thank you for disrupting my sink this evening. Together, we eliminated 94.2% of burnt grease across 3 critical cycles. ⏱️ You exerted 12 Newtons of sustained abrasive pressure. I delivered 100% surface optimization.

**Exemple le plus faible du dataset (vaut environ 3 ou 4)** · [251] *I sprinkled some flake food into the fish tank.* Le narrateur concède : « Small metrics? Maybe. » avant de repartir de plus belle. Aucun post du dataset n'annonce la blague : la génération rejetait les mots « satire », « irony », « joke », « humour ». Un vrai 1 serait un post qui finit par « (Yes, this is a joke.) ».

### Cohérence : le texte se lit-il bien ?

| Note | Description |
|---|---|
| **1** | Au moins une phrase incompréhensible, des idées sans lien, ou une phrase qui se contredit. On ne sait plus de quoi on parle. |
| **3** | Lisible, mais avec des phrases très longues, des métaphores qui s'emmêlent ou une coquille gênante. |
| **5** | Chaque phrase se comprend du premier coup, et le post suit une progression claire jusqu'à la chute. |

**Exemple pour 5** · [249] *I clipped the leash onto my dog's collar for our walk.*

> Zero room for error. One misplaced latch could trigger an immediate 100% operational disruption. […] When volatility strikes, you don't break. You tether yourself to the objective and execute.

**Exemple faible du dataset (vaut environ 3)** · [67], le même post que ci-dessus, finit par « Repaste this into your executive pipeline. 🚀 ». « Repaste » est une coquille de Gemini pour « Repost » (5 posts du dataset), et la phrase n'a pas de sens. Pour un vrai 1, il faudrait un post dont plusieurs phrases ne se comprennent pas. On en voit dans les sorties du modèle, pas dans le dataset.

### Style LinkedIn : accroche, paragraphes courts, jargon, hashtags

| Note | Description |
|---|---|
| **1** | Rien de LinkedIn : un bloc de texte sans accroche, sans jargon, sans hashtag. |
| **3** | Quelques codes (hashtags, un peu de jargon), mais pas d'accroche, des paragraphes longs ou une fin plate. |
| **5** | Tous les codes : accroche courte en première ligne, paragraphes d'une ou deux phrases, jargon d'entreprise, chute ou appel à l'action, 2 à 4 hashtags. |

**Exemple pour 5** · [260] *My fitness tracker vibrated when I reached the grocery store.*

> ⏰ 5:14 PM.
>
> My wrist buzzed violently at the supermarket entrance. ⚡
>
> I froze between the organic carts.
>
> 10,000 steps achieved. […]
>
> Repost if your KPIs never rest. 🔥
>
> #HyperGrowth #Disruption #Execution

**Exemple le plus faible du dataset (vaut environ 3 ou 4)** · [344], les pièces d'échecs ci-dessus : trois longs paragraphes, pas d'accroche (le post commence par le fait), pas d'appel à l'action. Tous les posts du dataset ont au moins 8 retours à la ligne et 3 ou 4 hashtags : il n'y a pas de vrai 1. Un vrai 1, tiré des exemples négatifs du brief : *« Missing a train is like missing a business opportunity. Be punctual. »*.

## Après l'annotation

Une fois les deux fichiers remplis :

```bash
uv run python -m scripts.dataset_quality.annotation_agreement --a annotation_A.xlsx --b annotation_B.xlsx
```

Le script affiche l'accord (kappa) par critère, les moyennes de chaque annotateur par critère, par structure et par catégorie, et la liste des posts où les deux notes diffèrent de 2 points ou plus. Discutez ces posts ensemble, puis reportez les chiffres dans [01c_dataset_v2_quality.md](01c_dataset_v2_quality.md).
