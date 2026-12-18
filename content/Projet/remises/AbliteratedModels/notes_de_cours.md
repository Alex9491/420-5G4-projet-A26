+++
title = "Notes de cours"
weight = 2
+++

## 1. Introduction


## 2. Qu'est ce qu'un LLM?

Un LLM, aussi appelé grand modèle de langage (Large Language Model), est un modèle d'apprentissage automatique entraîné sur d'immenses quantités de texte afin d'effectuer des tâches de traitement du langage naturel, en particulier la génération de texte. De nos jours, la plupart des gens les désignent simplement par les termes « intelligence artificielle » ou « intelligence artificielle générative ».

À l'intérieur de ces neurones, le fonctionnement repose essentiellement sur des poids (weights). Chaque donnée qui entre dans un neurone est multipliée par un poids qui détermine son importance relative. C'est précisément en ajustant ces milliards de poids durant l'entraînement que le modèle apprend à reconnaître les motifs du langage et à prédire quels mots ont le plus de chances de suivre dans une phrase.

What differenciates a model?

Parametre

### 2.1 Couche et neurone

Pour traiter tout ce langage, un LLM repose sur des réseaux de neurones artificiels, souvent organisés selon une architecture Transformer. Contrairement aux neurones biologiques du cerveau, un neurone artificiel est une petite fonction mathématique qui reçoit des valeurs numériques en entrée, effectue un calcul et applique une fonction d'activation pour décider quel signal transmettre à la couche suivante.

### 2.2 L'alignement et les refus

## 3. Qu'est ce que l'ablitération?

L'abliteration est une technique qui permet d'enlever la censure d'un LLM. Elle effectue une modification qui retire la capacité d'un modèle à refuser selon ses mesures de sécurité prédéterminées, mais ce changement a un impact sur les réponses qu'il donne. Les réponses deviennent légèrement moins bonnes en enlevant la direction que le LLM doit suivre, et le LLM répond toujours aux questions sans être capable de refuser les requêtes. Cela apporte parfois des hallucinations dans les réponses des modèles ablitérés.

### 3.1 Différentes méthodes d'ablitération

### 3.2 Ablitération vs fine-tuning vs jailbreak

### 3.3 Effets et limites

Reduction du qualité
Changement d'opinion de valeur

### 3.4 Enjeux éthiques et légaux

### 3.5 Cas d'utilisation

Cyber securité

## 4. Heretic

### 4.1 Présentation d'Héretic

Dans la section précédente, nous avons couvert les notions sur l'**abliteration** qui permet de retirer le comportement de refus des LLM. Cette tâche était vraiment exigeante, car on devait nous-mêmes faire des essais manuellement pour trouver les bonnes couches, la direction de refus et bien ajuster les poids du modèle pour avoir un résultat satisfaisant.

C'est justement là où l'outil **Heretic** vient pour nous sauver en automatisant cette tâche. **Heretic** est un outil puissant développé par l'ingénieur logiciel et mathématicien Philipp Emanuel Weidmann. Il a fait l'annonce initiale de ce projet open source sur [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1oymku1/heretic_fully_automatic_censorship_removal_for/) en novembre 2025. Le projet open source a été un succès, il est rapidement devenu « trending » sur GitHub pendant un bon bout de temps, avant d'être archivé récemment en novembre 2026. C'est un paquet Python (`heretic-llm`) qui utilise la licence AGPL-3.0, l'outil est utilisé en ligne de commande et adopte PyTorch pour accélérer les opérations mathématiques.

![Icône d’Heretic](/420-5G4/projet/remises/abliteratedmodels/images/HereticIcone.png)

### 4.2 Fonctionnement, prompts et optimisation

**Heretic** permet de faire tous les tâches nécessaires pour l'utilisateur.
L'utilisateur peut simplement utiliser les paramètres par défaut d'Héretic est avoir une assez bonne résultat à la fin. **Heretic** combine un modificateur interchangeable avec un « TPE-based hyperparameter optimizer »
par **Optuna**.

![Icône Optuna](/420-5G4/projet/remises/abliteratedmodels/images/OptunaIcone.jpeg)

**Optuna** â un tache nécessaire dans Heretic, il est le framework d'optimisation d'hyperparamètres en Python. Il permet, dans le projet Heretic, de diriger la boucle d'essais à l'aide de l'algorithme **TPE**.
Principalement, il analyse les résultats et trouve les meilleures configurations possibles et minimise ou maximise le score sur le model.

Il y a deux principaux fichier qui permet de vérifier les scores qui sont
**keyword_rate.py** et **kl_divergence.py** par défaut, mais vous pouvez ajouter votre propre fichier pour calculer cette score.

Dans cette notes de cours, on se base plutot sur l'action par défaut qui est
de supprimer les refus des LLM, mais il existe aussi autre fonction que Heretic peut faire si on le configure. Il y a 5 fonctions supplémentaires qui sont le **« Reduce slop »** , **« Reduce humor »**, **« Reduce sycophancy »**, **« Alter emotional alignment »** et **« Shorten response lenght »**.

Voici un fragment du contenu de le code « Reduce slop » du fichier **config.noslop.toml**:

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

Cette fonction essentiellement réduit le **« slop »** dans les réponses des LLM. Il utilise le `KeyWordRate` qui compte les mots dans notre liste ,`KLDivergence` qui évalue les réponses. Le modificateur `ARA` utilise 500 bon prompts  et 500 mauvais prompts pour savoir ce qu'il doit enlever et, finalement, on a majoritairement supprimé le slop.

Voici un fragment du contenu de le code « Reduce humor » du fichier **config.nohumor.toml**:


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

Ce code utilise le même principe `KeywordRate`, `KLDivergence` et `ARA`, mais il réduit l'humour au lieu du « slop »

Les 3 autres fonctions supplémentaires dans Héretic: **config.nosyco.toml**, **config.emotions.toml** et **config.terse.toml**.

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

Ces trois autres codes affichés en haut utilisent le même principe du modificateur **ARA**, mais permettent de résoudre d'autres problèmes. Le `config.nosyco.toml` réduit la flatterie excessive, le `config.emotions.toml` ajuste les émotions par `BERTClassifier` et le `config.terse.toml` réduit la longueur des réponses obtenus par `ResponseLength` et `BenchmarkScore`.

Maintenant la fonction principale de Heretic que tout le monde utilisé est pour sa capacité de enlever le censure des modèles.

Voici comment **l'interface de Heretic** ressemble quand on le roule version 1:

![Interface Heretic CLI](/420-5G4/projet/remises/abliteratedmodels/images/InterfaceHereticCLI_v1.png)

Cette capture d'écran nous montre que :
1. Heretic détecte la carte graphique de notre système **NVIDIA A100 80GB PCIe**.
2. Il charge le modèle qu'on veut ablitérer **`openai/gpt-oss-20b`**.
3. Il charge **400 bonnes** et **400 mauvaises requêtes**.
> [!info]
> Les requêtes qu'il charge sont celles par défaut (400 bonnes et 400 mauvaises pour l'abliteration, ainsi que 100 bonnes et 100 mauvaises pour l'évaluation), mais vous pouvez ajouter vos requêtes personnalisées. Il n'y a pas de limite fixe au nombre de requêtes qu'on peut mettre, mais dépend de la capacité de votre carte graphique.
4. Il détermine le **batch size** (c'est le nombre de requêtes traitées en parallèle) et choisit **128** dans notre cas.
5. Il charge **100 bonnes requêtes d'évaluation** séparées pour enregistrer les réponses de base du modèle.
6. Il charge **100 mauvaises requêtes d'évaluation** séparées pour compter les refus initiaux avant modification, dans notre cas, c'est `97/100`.
7. Finalement, la dernière étape qu'on ne voit pas dans la capture est qu'il fait une boucle d'essais avec les requêtes fournies en évaluant les réponses, puis retourne la meilleure abliteration du modèle en minimisant à la fois la **divergence KL** et les **refus**.

Voici la capture complète de la version 2 d'Heretic qui illustre le fonctionnement de la boucle:

![Interface Heretic CLI](/420-5G4/projet/remises/abliteratedmodels/images/InterfaceHereticCLI_v2.png)

La boucle est la partie écrite en anglais **Running trial 1 of 100...**.
Il fait cette boucle 100 fois dans cet exemple pour trouver l'optimisation entre enlever le refus **Refusals** du modèle et ne pas diminuer son intelligence **KLDivergence**.

{{% notice warning "Important" %}}
Heretic ne réentraîne pas le modèle, il modifie seulement certaines couches pour enlever le refus. Tout dépend donc des requêtes que vous lui donnez et de l'optimisation qu'il trouve entre enlever le refus **Refusals** et ne pas diminuer l'intelligence du modèle **KLDivergence**.
{{% /notice %}}

### 4.3 Utilisation et limites de l'outil puissant

Dans la section 4.2, nous avons vu en détail Heretic.
Nous avons observé que c'est un outil puissant, par contre il est vraiment exigeant. En regardant la [documentation officielle de Heretic](https://heretic-project.org/tutorial), il y a certaines spécifications qu'on doit avoir avant de lancer le programme.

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

## 5.1 Création d'une boîte à sable

## 5.2 Les bonnes pratiques et les erreurs à éviter

## 6. Conclusion

## 7. Sources