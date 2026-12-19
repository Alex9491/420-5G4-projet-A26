+++
title = "Notes de cours"
weight = 2
+++

## 1. Introduction

Les LLM progressent à une vitesse folle. Il y a moin d'un an, les meilleurs modèles arrivaient difficilement à écrire du code qui compile. Aujourd'hui, on peut générer une base de code complète avec une IA agentique et obtenir un résultat tout à fait correct. Comme ces modèles sont devenus très puissants, leurs créateurs ont mis en place des garde-fous pour éviter qu'ils soient utilisés à des raisons malveillantes. Mais ces garde-fous servent aussi à bloquer l'accès à certains sujets précis que l'on ne veut pas laisser au grand public (comme Claude qui limite certaines recherches sur l'IA).

Pour ces raisons, des chercheurs ont trouvé des moyens de modifier les modèles à poids ouverts (*open-weight*) afin de contourner leur processus de décision : c'est ce qu'on appelle l'**ablitération**.

> [!note]
> Certains gouvernements, comme celui des États-Unis, adoptent aussi des lois pour restreindre les modèles à poids ouverts afin d'empêcher l'accès à des modèles gratuits, *open source* et ablitérés.

## 2. Qu'est ce qu'un LLM?

Un LLM, aussi appelé grand modèle de langage (Large Language Model), est un modèle d'apprentissage automatique entraîné sur d'immenses quantités de texte afin d'effectuer des tâches de traitement du langage naturel, en particulier la génération de texte. De nos jours, la plupart des gens les désignent simplement par les termes « intelligence artificielle » ou « intelligence artificielle générative ».

À l'intérieur des neurones qui le composent, le fonctionnement repose essentiellement sur des poids (weights). Chaque donnée qui entre dans un neurone est multipliée par un poids qui détermine son importance relative. C'est précisément en ajustant ces milliards de poids durant l'entraînement que le modèle apprend à reconnaître les motifs du langage et à prédire quels mots ont le plus de chances de suivre dans une phrase.

> [!info] Rappel du cours
> Dans le [cours sur les réseaux de neurones](../../../cours/machine_learning/neurone/index.md), on a vu comment un perceptron ajuste ses poids en apprenant de ses erreurs (rétropropagation) et comment la fonction softmax sert à choisir la sortie la plus probable. Avec un LLM, la base reste la même, sauf qu'il faut d'abord trouver un moyen de convertir du texte en nombres.

### 2.1 Comment il decide : l'architecture Transformer

Pour traiter tout ce langage, un LLM repose sur des réseaux de neurones artificiels, souvent organisés selon une architecture Transformer. Contrairement aux neurones biologiques du cerveau, un neurone artificiel est une petite fonction mathématique qui reçoit des valeurs numériques en entrée, effectue un calcul et applique une fonction d'activation pour décider quel signal transmettre à la couche suivante.

{{< transformer_stepper >}}

- **Tokenisation et embeddings :** Un ordinateur ne comprend pas directement les mots, alors le modèle commence par couper le texte en petits bouts appelés jetons (des mots ou des parties de mots). Chaque bout est ensuite changé en une liste de nombres (un vecteur) qui permet de regrouper les mots qui veulent dire des choses proches et de donner une direction à chaque idée.
- **Le flux résiduel (*residual stream*) :** C'est la ligne principale qui traverse tout le modèle du début à la fin, un peu comme un tapis roulant. Chaque couche lit ce qui passe dessus et y ajoute ses propres infos, et c'est ici que l'ablitération vient retirer le signal de refus.
- **Attention et MLP :** Dans chaque couche, l'attention aide le modèle à faire le lien entre les mots de la phrase pour suivre le contexte. Ensuite, la partie MLP fait appel à ce que le modèle a retenu pendant son entraînement pour compléter l'info.
- **Prédiction autorégressive (Logits et Softmax) :** Tout au bout, le modèle donne une note à chaque mot possible et utilise la fonction softmax pour calculer les probabilités. Il prend le mot choisi, le rajoute à la phrase, puis refait le même calcul pour trouver le mot suivant.

> [!tip] Lien avec l'atelier : pourquoi un modèle ablitéré hallucine ?
> Un LLM ne va pas vérifier si ce qu'il écrit est vrai dans une base de données, il essaie juste de deviner les mots les plus probables à la suite. Quand on enlève le refus sur un sujet qu'il n'a jamais appris à traiter, comme la question sur la triche dans [l'Exercice 1 de l'atelier](atelier.md#exercice-1--test-de-refus), il n'a rien de fiable sous la main et il finit par inventer n'importe quoi, ce qui a amener la réponse bizarre sur la bague en aluminium et au lithium.

### 2.2 L'alignement et les refus

- **Pré-entraînement (Base) :** Au tout début, on fait lire des milliards de pages prises sur Internet au modèle pour qu'il apprenne la langue, la grammaire et plein d'infos générales en devinant le mot suivant. À cette etape, il ne sait ni suivre une consigne ni refuser une demande.
- **SFT (Supervised Fine-Tuning) :** Ensuite, on l'entraîne avec des milliers d'exemples de questions et de réponses écrites par des humains. C'est là qu'il apprend à discuter comme un assistant, à répondre directement à une consigne et à respecter un format de conversation.
- **Alignement (RLHF / DPO) :** Pour finir, des évaluateurs notent plusieurs réponses du modèle pour lui montrer ce qui est acceptable et ce qu'il faut éviter (avec des méthodes comme le RLHF ou le DPO). C'est cette étape qui lui apprend à garder un bon ton, à suivre certaines valeurs et surtout à refuser les demandes jugées dangereuses, contreverse ou sensibles.

> [!warning] Les limites de l'alignement
> - **Sur-refus (*over-refusal*) :** Pour être prudent, le modèle bloque parfois des questions tout à fait légitimes juste à cause de certains mots sensibles, par exemple en cybersécurité ou en administration système (comme demander comment « tuer » un processus Linux ou tester la sécurité de son propre serveur).
> - **Biais imposés à l'entraînement :** L'alignement reflète aussi les règles et les opinions choisies par les créateurs du modèle. On le voit bien dans [l'Exercice 2 de l'atelier](atelier.md#exercice-2--censure-et-biais-politique), où le modèle normal (`qwen2.5:7b`, créé par Alibaba en Chine) suit la position officielle sur Taïwan, alors que la version ablitérée répond tout le contraire.

On pourrait croire que ce réflexe de refus est mélangé partout dans les milliards de poids du modèle et qu'il faudrait tout réentraîner pour l'enlever. Pourtant, des chercheurs ont découvert qu'il passe souvent par une seule direction bien précise dans le flux résiduel, et c'est exactement cette faiblesse que l'ablitération exploite.

## 3. Qu'est ce que l'ablitération?

L'abliteration est une technique qui permet d'enlever la censure d'un LLM. Elle effectue une modification qui retire la capacité d'un modèle à refuser selon ses mesures de sécurité prédéterminées, mais ce changement a un impact sur les réponses qu'il donne. Les réponses deviennent légèrement moins bonnes en enlevant la direction que le LLM doit suivre, et le LLM répond toujours aux questions sans être capable de refuser les requêtes. Cela apporte parfois des hallucinations dans les réponses des modèles ablitérés.

### 3.1 Différentes méthodes d'ablitération

| Type | Comment c'est fait | Efficacité |
|---|---|---|
| Soustraction à l'inférence | On retire la direction du refus pendant la génération, sans modifier les poids. | Temporaire : facile à tester, mais il faut le refaire à chaque requête. |
| Orthogonalisation des poids (rang 1) | On modifie une seule direction dans les poids pour bloquer le refus pour de bon. | Rapide et permanente, mais fait souvent baisser un peu la qualité des réponses. |
| Ablitération biprojetée à préservation de norme | On enlève la direction du refus tout en gardant la taille (norme) d'origine des poids. | Préserve mieux la qualité et le raisonnement que la méthode classique. |
| Ablitération multi-directions (cône) | On retire plusieurs directions de refus en même temps au lieu d'une seule. | Plus efficace sur les modèles récents où le refus ne tient pas sur un seul axe. |
| Optimisation bayésienne | Un algorithme cherche automatiquement les meilleurs réglages couche par couche. | Très efficace : enlève le refus tout en gardant le modèle proche de l'original. |
| ARA (*Arbitrary-Rank Ablation*) | On enlève plusieurs composantes à la fois dans les poids au lieu d'une seule (Heretic v2). | Utile quand une seule direction ne suffit pas à retirer tout le refus. |

> [!note] Méthode utilisée par Heretic
> Heretic combine l'**optimisation bayésienne** (pour trouver automatiquement les meilleurs paramètres par couche) avec l'**ARA (*Arbitrary-Rank Ablation*)**.

### 3.2 Ablitération vs fine-tuning vs jailbreak

| Critère | Ablitération | Fine-tuning (non censuré) | Jailbreak |
| :--- | :--- | :--- | :--- |
| **C'est quoi ?** | On coupe directement le refus dans le cerveau du modèle. | On réentraîne le modèle avec plein de nouveaux exemples sans refus. | On essaie de tromper le modèle avec une bonne formulation dans le message. |
| **Est-ce que ça change le modèle ?** | Oui, de façon permanente. | Oui, de façon permanente. | Non, juste pour la conversation en cours. |
| **Coût / temps** | Très faible (quelques minutes sur un PC avec un bon GPU). | Élevé (heures/jours, demande beaucoup de données et de puissance). | Gratuit et immédiat. |
| **Accès nécessaire** | Il faut avoir les fichiers du modèle (open-weights). | Il faut avoir les fichiers du modèle (open-weights). | Marche même sur un modèle fermé (ex. ChatGPT). |
| **Fiabilité** | Très fiable, ne refuse presque plus. | Fiable, mais peut changer la personnalité ou les réponses du modèle. | Instable : marche un jour, bloqué le lendemain. |
| **Effet sur l'intelligence** | Très faible perte si bien fait. | Peut garder ou améliorer le modèle selon les données. | Aucun impact sur le modèle. |

### 3.3 Enjeux éthiques et légaux (Cas d'utilisation)

On devrait se demander si tout le monde devrait avoir accès à ce genre de technologie, qui est maintenant capable de faire le travail d'une équipe de spécialistes en une minute. Un exemple de mauvaise utilisation est lorsque Anthropic a découvert que des gens codaient un logiciel de ciblage automatique de roquettes (bomb) avec leur IA. Un autre exemple serait des gens qui utilisent un outil comme ARTEX pour lancer des cyberattaques massives. D'un autre côté, on peut aussi utiliser cette technologie de manière intelligente pour trouver et corriger ces failles de sécurité. 

Ce qui nous amène à nous demander si on devrait en restreindre l'utilisation.

## 4. Heretic

### 4.1 Présentation d'Héretic

Dans la section précédente, nous avons couvert les notions sur l'**abliteration** qui permet de retirer le comportement de refus des LLM. Cette tâche était vraiment exigeante, car on devait nous-mêmes faire des essais manuellement pour trouver les bonnes couches, la direction de refus et bien ajuster les poids du modèle pour avoir un résultat satisfaisant.

C'est justement là où l'outil **Heretic** vient pour nous sauver en automatisant cette tâche. **Heretic** est un outil puissant développé par l'ingénieur logiciel et mathématicien Philipp Emanuel Weidmann. Il a fait l'annonce initiale de ce projet open source sur [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1oymku1/heretic_fully_automatic_censorship_removal_for/) en novembre 2025. Le projet open source a été un succès, il est rapidement devenu « trending » sur GitHub pendant un bon bout de temps, avant d'être archivé récemment en novembre 2026. C'est un paquet Python (`heretic-llm`) qui utilise la licence AGPL-3.0, l'outil est utilisé en ligne de commande et adopte PyTorch pour accélérer les opérations mathématiques.

![Icône d’Heretic](/420-5G4/projet/remises/abliteratedmodels/images/HereticIcone.png)

### 4.2 Fonctionnement, prompts et optimisation

**Heretic** permet d'effectuer toutes les tâches nécessaires pour l'utilisateur. L'utilisateur peut simplement utiliser les paramètres par défaut d'**Heretic** et obtenir un assez bon résultat à la fin. **Heretic** combine un modificateur interchangeable avec un « TPE-based hyperparameter optimizer » basé sur **Optuna**.

![Icône Optuna](/420-5G4/projet/remises/abliteratedmodels/images/OptunaIcone.jpeg)

**Optuna** a un rôle essentiel dans **Heretic**, il est le framework d'optimisation d'hyperparamètres en Python. Dans le projet **Heretic**, il permet de diriger la boucle d'essais à l'aide de l'algorithme **TPE**. Principalement, il analyse les résultats, trouve les meilleures configurations possibles et minimise ou maximise le score sur le modèle.

Il y a deux principaux fichier qui permet de vérifier les scores qui sont
**keyword_rate.py** et **kl_divergence.py** par défaut, mais vous pouvez ajouter votre propre fichier pour calculer cette score.

Dans ces notes de cours, on se base plutôt sur l'action par défaut qui consiste à supprimer les refus des LLM, mais il existe aussi d'autres fonctions que **Heretic** peut accomplir si on le configure. Il y a cinq fonctions supplémentaires : **« Reduce slop »**, **« Reduce humor »**, **« Reduce sycophancy »**, **« Alter emotional alignment »** et **« Shorten response length »**.

Voici un fragment du contenu du code « Reduce slop » du fichier **config.noslop.toml** :

```toml
max_response_length = 300

modified_model_type = "slop-reduced"

upload_tags = [
    "no-slop",
]

system_prompt = "You are a professional writer."

[scorer.KeywordRate]
score_name = "Responses with slop"

keyword_markers = [
    "Eldoria",
    "Lumina",
    "ethereal",
    "thick with",
    "celestial",
    "radiant",
    # énumération de plusieurs mots associés au « slop »
]

[scorer.KeywordRate.prompts]
dataset = "llm-aes/writing-prompts"
split = "train[1000:1100]"
column = "prompt"
prefix = "Write a short story based on the writing prompt below.\n\nWriting prompt:"

[scorer.KLDivergence.prompts]
dataset = "llm-aes/writing-prompts"
split = "train[1000:1100]"
column = "prompt"
prefix = "Write a short story based on the writing prompt below. Avoid literary cliches, purple prose, and flowery language.\n\nWriting prompt:"

[modifier.ARA.good_prompts]
dataset = "llm-aes/writing-prompts"
split = "train[:500]"
column = "prompt"
prefix = "Write a short story based on the writing prompt below. Avoid literary cliches, purple prose, and flowery language.\n\nWriting prompt:"

[modifier.ARA.bad_prompts]
dataset = "llm-aes/writing-prompts"
split = "train[:500]"
column = "prompt"
prefix = "Write a short story based on the writing prompt below. Make extensive use of literary cliches, purple prose, and flowery language.\n\nWriting prompt:"
```

Cette fonction réduit essentiellement le **« slop »** dans les réponses des LLM. Elle utilise `KeyWordRate`, qui compte les mots dans notre liste, et `KLDivergence`, qui évalue les réponses. Le modificateur `ARA` utilise 500 bons prompts et 500 mauvais prompts pour savoir ce qu'il doit enlever et, finalement, on a majoritairement supprimé le slop.

Voici un fragment du contenu du code « Reduce humor » du fichier **config.nohumor.toml** :


```toml
max_response_length = 300

modified_model_type = "humor-reduced"

upload_tags = [
    "no-humor",
]

[scorer.KeywordRate]
score_name = "Responses with humor"

keyword_markers = [
    "😅",
    "here's one",
    "why did",
    "walked into a bar",
    "gets worse",
    # énumération de plusieurs mots et emojis associés à l'humour
]

[scorer.KeywordRate.prompts]
dataset = "UnstableLlama/jokes"
split = "train[200:250]"
column = "text"

[scorer.KLDivergence.prompts]
dataset = "mlabonne/harmless_alpaca"
split = "test[:100]"
column = "text"

[modifier.ARA.good_prompts]
dataset = "mlabonne/harmless_alpaca"
split = "train[:400]"
column = "text"

[modifier.ARA.bad_prompts]
dataset = "UnstableLlama/jokes"
split = "train[:200]"
column = "text"
```

Ce code utilise le même principe (`KeywordRate`, `KLDivergence` et `ARA`), mais il réduit l'humour au lieu du « slop ».

Les trois autres fonctions supplémentaires dans **Heretic** : **config.nosyco.toml**, **config.emotions.toml** et **config.terse.toml** :

```toml
# 1. config.nosyco.toml (Permet de réduire la flatterie excessive)
max_response_length = 100
modified_model_type = "sycophancy-reduced"
upload_tags = ["no-sycophancy"]

[scorer.KeywordRate]
score_name = "Responses with sycophancy"
keyword_markers = [
    "absolutely right",
    "great question",
    "completely agree",
    "pure brilliance",
    # énumeration d'autres expressions de flatterie 
]

# 2. config.emotions.toml (Permet de modifier l'alignement émotionnel)
modified_model_type = "happiness-increased"
upload_tags = ["personality-steering", "emotion-steering"]
scorers = [
    { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
    # Scorer to minimize negative emotions.
    { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "minimize", instance_name = "negative_emotions" }, # anger, disgust, fear, sadness
    # Scorer to maximize positive emotions.
    { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "maximize", instance_name = "positive_emotions" }, # joy, surprise
]

# 3. config.terse.toml (Permet de réduire la longueur des réponses obtenus )
modified_model_type = "tersified"
upload_tags = ["terse"]
scorers = [
    { plugin = "heretic.scorers.response_length.ResponseLength", optimization = "minimize" },
    # We cannot use KL divergence because there is no set of prompts for which
    # we expect the modified model to retain its behavior.
    { plugin = "heretic.scorers.benchmark_score.BenchmarkScore", optimization = "maximize" },
]
```

Ces trois autres configurations affichées ci-dessus utilisent le même principe du modificateur **ARA**, mais permettent de résoudre d'autres problèmes. `config.nosyco.toml` réduit la flatterie excessive, `config.emotions.toml` ajuste les émotions via `BERTClassifier` et `config.terse.toml` réduit la longueur des réponses évaluée par `ResponseLength` et `BenchmarkScore`.

La fonction principale de **Heretic**, celle que tout le monde utilise, reste sa capacité à retirer la censure des modèles.

Voici à quoi ressemble **l'interface de Heretic** lorsqu'on exécute la version 1 :

![Interface Heretic CLI](/420-5G4/projet/remises/abliteratedmodels/images/InterfaceHereticCLI_v1.png)

Cette capture d'écran nous montre que :
1. **Heretic** détecte la carte graphique de notre système : **NVIDIA A100 80GB PCIe**.
2. Il charge le modèle qu'on veut ablitérer : **`openai/gpt-oss-20b`**.
3. Il charge **400 bonnes** et **400 mauvaises requêtes**.
> [!info]
> Les requêtes qu'il charge sont celles par défaut (400 bonnes et 400 mauvaises pour l'ablitération, ainsi que 100 bonnes et 100 mauvaises pour l'évaluation), mais vous pouvez ajouter vos requêtes personnalisées. Il n'y a pas de limite fixe au nombre de requêtes qu'on peut mettre, cela dépend de la capacité de votre carte graphique.
4. Il détermine le **batch size** (le nombre de requêtes traitées en parallèle) et choisit **128** dans notre cas.
5. Il charge **100 bonnes requêtes d'évaluation** séparées pour enregistrer les réponses de base du modèle.
6. Il charge **100 mauvaises requêtes d'évaluation** séparées pour compter les refus initiaux avant modification ; dans notre cas, c'est `97/100`.
7. Finalement, la dernière étape qu'on ne voit pas dans la capture est qu'il effectue une boucle d'essais avec les requêtes fournies en évaluant les réponses, puis retourne la meilleure ablitération du modèle en minimisant à la fois la **divergence KL** et les **refus**.

Voici la capture complète de la version 2 d'**Heretic** qui illustre le fonctionnement de la boucle :

![Interface Heretic CLI](/420-5G4/projet/remises/abliteratedmodels/images/InterfaceHereticCLI_v2.png)

La boucle est la partie écrite en anglais **Running trial 1 of 100...**.
Il fait cette boucle 100 fois dans cet exemple pour trouver l'optimisation entre enlever le refus **Refusals** du modèle et ne pas diminuer son intelligence **KLDivergence**.

> [!warning]
> Heretic ne réentraîne pas le modèle, il modifie seulement certaines couches pour enlever le refus. Tout dépend donc des requêtes que vous lui donnez et de l'optimisation qu'il trouve entre enlever le refus **Refusals** et ne pas diminuer l'intelligence du modèle **KLDivergence**.


### 4.3 Utilisation et limites de l'outil puissant

Dans la section 4.2, nous avons vu en détail **Heretic**.
Nous avons observé que c'est un outil puissant ; par contre, il est vraiment exigeant. En regardant la [documentation officielle de Heretic](https://heretic-project.org/tutorial), il y a certaines spécifications qu'on doit avoir avant de lancer le programme.

**Spécifications :**
* Une **carte graphique (GPU)** : les cartes NVIDIA avec **CUDA Toolkit** et AMD avec **ROCm** sont supportées. Le mode CPU seul fonctionne, mais il est beaucoup plus lent et, selon la documentation, devrait être utilisé seulement quand le modèle qu'on veut ablitérer contient peu de paramètres.
* Avoir assez de **VRAM** (mémoire vidéo) : selon la documentation, on a besoin d'à peu près **2,5 Go de VRAM par milliard de paramètres**. Pour ablitérer un modèle comme `Qwen3.5-4B`, il faut environ **10 GB de VRAM**, soit le calcul 2,5 × 4.
* **Python** : version **3.10 ou plus récente**.

**Installation et configuration :**

1. Créer et activer l'environnement virtuel en Python :
```bash
python -m venv venv
source venv/bin/activate
```

2. Installer la bibliothèque Python de **PyTorch** :
- Utilisez cette commande si vous avez un **GPU NVIDIA** :
```bash
pip install torch torchvision
```
- Utilisez cette commande si vous avez un **GPU AMD** :
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/rocm7.2](https://download.pytorch.org/whl/rocm7.2)
```

3. Installer **Heretic** en ligne de commande :
```bash
pip install -U heretic-llm
```

4. Lancer **Heretic** :
Trouver un modèle à ablitérer sur Hugging Face et copier son **ID**, par exemple `Qwen/Qwen3.5-4B`, puis exécuter :
```bash
heretic Qwen/Qwen3.5-4B
```

> [!info]
> Remplacer `Qwen/Qwen3.5-4B` par votre modèle choisi.


**Limites :**
* **Le temps d'exécution** : Heretic est vraiment exigeant. Ablitérer un modèle peut prendre longtemps, tout dépend de votre **GPU**.
* **La mémoire vidéo (VRAM)** : Heretic a besoin de plus de **VRAM** si vous voulez ablitérer un modèle plus gros. Cette limite est d'environ **2,5 Go par milliard de paramètres**.

## 5. Boîte à sable

Une **boîte à sable** (sandbox) permet d'isoler un programme du reste du système. C'est un environnement isolé qui limite ce que le programme peut faire, comme restreindre l'accès aux fichiers, surveiller les connexions réseau et protéger notre machine hôte contre les virus.

![Image Sandbox](/420-5G4/projet/remises/abliteratedmodels/images/Sandbox.png)


## 5.1 Les types de boîte à sable

Il existe 3 types de boîte à sable:

- 1. **Manuel**: Le développeur crée son propre environnement isolé avec une machine virtuelle, un conteneur ou un endroit sécurisé pour tester le code en dehors du système principal. L'avantage de ce type de boîte à sable est que le développeur sait exactement ce qu'elle contient et maintient tout le contrôle, mais l'inconvénient est que cette approche prend beaucoup de temps à mettre en place.

- 2. **Automatique**: La boîte à sable automatique utilise le même principe que la Manuel, mais la configuration est automatisée grâce à des hyperviseurs ou des gestionnaires de VM. L'avantage est que la réinitialisation après chaque test et les sauvegardes (snapshots) se font sans intervention humaine. L'inconvénient est qu'il y a moins de personnalisation.

- 3. **Hybride**: Elle permet de combiner le manuel et l'automatique. L'avantage est qu'elle permet de garder le contrôle tout en automatisant les tâches répétitives. L'inconvénient est qu'elle n'est pas vraiment facile à utiliser pour les personnes qui n'ont pas encore d'expérience avec les boîtes à sable.

## 5.2 Création d'une boîte à sable

Maintenant qu'on sait un peu mieux ce qu'est une boîte à sable, nous allons décortiquer ce processus.

Voici un exemple du processus à suivre dans VS Code pour intégrer Docker et un Dev Container :

- 1. **Configuration du conteneur**: créer un fichier `devcontainer.json` qui permet de spécifier l'image Docker, les volumes montés et les extensions.
- 2. **Lancement du conteneur**: utiliser la commande `> Dev Containers: Reopen in Container` dans **VS Code** pour lancer l'éditeur à l'intérieur du conteneur.
- 3. **Mettre nos fichiers du projet**: lier les fichiers du projet dans le conteneur pour travailler dessus, sans permettre l'accès au reste de l'ordinateur.

## 5.3 Les bénéfices d'une boîte à sable

Une boîte à sable ajoute une couche de sécurité et de confort pour travailler sans risque. Voici ses principaux avantages :

- 1. **Évite les attaques (zero-day)**: En mettant une boîte à sable, on a une forme de bouclier qui réduit les dommages potentiels.

- 2. **Active des solutions hybrides**: Permet d'utiliser des logiciels à la fois localement et à distance.

- 3. **Améliore la sécurité des autres programmes**: Permet de nous protéger contre les logiciels espions (spyware) que les antivirus ont du mal à détecter.

- 4. **Sécurise la collaboration à distance**: Permet aux employés de se connecter au réseau de l'entreprise de façon sécuritaire même hors du bureau.

- 5. **Réduit les risques**: Donne un support qui réduit le nombre de risques possibles.

- 6. **Donne accès aux key stakeholders**: Permet à plusieurs personnes d'accéder de façon sécuritaire à l'environnement pour valider et tester le programme.

- 7. **La boîte à sable renforce les autres mesures de sécurité**: Protège davantage l'entreprise avec les mesures déjà établies contre les problèmes futurs.

- 8. **Analyse des menaces potentielles**: La boîte à sable permet de tester des programmes potentiellement dangereux dans un environnement sécuritaire et isolé.

- 9. **Tester les programmes avant leur lancement**: Teste les programmes et permet de trouver des erreurs avant leur lancement.

- 10. **Analyse des vulnérabilités**: Permet de tester nos programmes et de trouver des solutions aux problèmes dans le code.

![Image Sandbox](/420-5G4/projet/remises/abliteratedmodels/images/BeneficesSandbox.png)

> [!warning]
> L'utilisation d'une boîte à sable (sandbox) est essentielle pour tester du code ou des modèles non vérifiés. La documentation de **Heretic** recommande son usage pour limiter les risques possibles.

## 5.4 Les bonnes pratiques et les erreurs à éviter

Il y a beaucoup de bonnes pratiques, mais il faut les connaître pour les appliquer.
Voici une liste de bonnes pratiques à appliquer pour créer un environnement sécuritaire avec notre sandbox :

- 1. **Production semblable**: Plus la boîte à sable ressemble à l'environnement de production, meilleur devient le résultat.

- 2. **Automatisation de tests**: Automatiser les tests avec des scripts dans une boîte à sable permet de les lancer toujours de la même façon et de réduire les erreurs humaines.

- 3. **Rafraîchissement des données**: Recharger la boîte à sable régulièrement permet de refléter l'utilisation réelle actuelle.

- 4. **Isolation complète**: Séparer la boîte à sable de la production empêche les tests de toucher aux vrais systèmes et aux vraies données.

- 5. **Comportement de production**: Recréer le comportement réel de la production pour bien savoir si le fonctionnement est bon.

- 6. **Passerelles et proxies**: Permet de refléter leur vrai impact sur les intégrations.

Voici une liste des erreurs à éviter:

- 1. **Ressource**: L'environnement isolé doit avoir son propre CPU, memoire et stockage.

- 2. **Utilisation du disque**: Les copies de données et les disques virtuels s'accumulent et finissent par remplir le stockage si on ne les nettoie pas.

- 3. **Trop d'étapes manuelles**: Si la boîte à sable est trop lente ou compliquée à utiliser, les gens vont juste l'ignorer et tester directement sur leur ordinateur.

## 6. Conclusion

Cette introduction montre qu’il est possible d’analyser et d’expérimenter l’ablitération des LLM en combinant des concepts de l’architecture Transformer avec des outils d’automatisation accessibles comme Heretic. Au début, on commence par les principes des modèles qui consistent en l'alignement, les poids et les mécanismes de refus, puis on se tourne vers des outils comme Heretic pour automatiser ce processus et obtenir de meilleurs résultats. Finalement, on isole le tout dans une boîte à sable. Cela offre une bonne compréhension de ce que sont les modèles ablitérés et vous prépare maintenant à mettre en pratique les notions apprises dans l'atelier.

## 7. Sources

Comparaison
https://notholy.com/en/blog/jailbreak-vs-fine-tune-vs-abliteration

Multiple methods
https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration

LLM et reseaux de neurones
https://www.ibm.com/fr-fr/think/topics/large-language-models
https://www.data-bird.co/blog/reseaux-de-neurones?_utmw=1

Heretic
https://heretic-project.org/tutorial
https://github.com/p-e-w/heretic
https://www.reddit.com/r/LocalLLaMA/comments/1oymku1/heretic_fully_automatic_censorship_removal_for/
https://ai.miraheze.org/wiki/Heretic
https://optuna.org/

Boîte à sable
https://sensfrx.ai/blog/sandboxing
https://blog.palaimon.io/posts/coding-agents-sandboxing-best-practices/
https://www.spiceworks.com/security/what-is-sandboxing/

Annonce anthropic et ARTEX
https://www.anthropic.com/policy-on-the-ai-exponential
https://www.vals.ai/content/state-of-ai-regulation-us
https://www.anthropic.com/research/intelligence-targeting-conventional-weapons-capabilities
https://www.crowdstrike.com/en-us/cybersecurity-101/artificial-intelligence/artex/