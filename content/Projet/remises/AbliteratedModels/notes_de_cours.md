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

![Icône d’Heretic](/420-5G4/projet/remises/abliteratedmodels/images/HereticIcon.png)

### 4.2 Fonctionnement, prompts et optimisation

**Heretic** permet de faire tous les tâches nécessaires pour l'utilisateur.
L'utilisateur peut simplement utiliser les paramètres par défaut d'Héretic est avoir une assez bonne résultat à la fin. **Heretic** combine un modificateur interchangeable avec un « TPE-based hyperparameter optimizer »
par **Optuna**.

![Icône Optuna](/420-5G4/projet/remises/abliteratedmodels/images/OptunaIcon.jpeg)

**Optuna** â un tache nécessaire dans Heretic, il est le framework d'optimisation d'hyperparamètres en Python. Il permet, dans le projet Heretic, de diriger la boucle d'essais à l'aide de l'algorithme **TPE**.
Principalement, il analyse les résultats et trouve les meilleures configurations possibles et minimise ou maximise le score sur le model.

Il y a deux principaux fichier qui permet de vérifier les scores qui sont
**keyword_rate.py** et **kl_divergence.py** par défaut, mais vous pouvez ajouter votre propre fichier pour calculer cette score.

Dans cette notes de cours, on se base plutot sur l'action par défaut qui est
de supprimer les refus des LLM, mais il existe aussi autre fonction que Heretic peut faire si on le configure. Il y a 5 fonctions supplémentaires qui sont le **« Reduce slop »** , **« Reduce humor »**, **« Reduce sycophancy »**, **« Alter emotional alignment »** et **« Shorten response lenght »**.

Voici un fragment du contenu de le code « Reduce slop » du fichier config.noslop.toml:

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

Voici un fragment du contenu de le code « Reduce humor » du fichier config.nohumor.toml:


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

La troisième fonctionnalité supplémentaire sur la liste est



### 4.3 Utilisation et limites de l'outil puissant

## 5. Boîte à sable

## 5.1 Création d'une boîte à sable

## 5.2 Les bonnes pratiques et les erreurs à éviter

## 6. Conclusion

## 7. Sources