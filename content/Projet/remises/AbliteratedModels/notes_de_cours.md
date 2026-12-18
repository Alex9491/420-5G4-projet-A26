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

C'est justement là où l'outil **Heretic** vient pour nous sauver en automatisant cette tâche. **Heretic** est un outil puissant développé par l'ingénieur logiciel et mathématicien Philipp Emanuel Weidmann. Il a fait le déploiement initial de ce projet open source sur [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1oymku1/heretic_fully_automatic_censorship_removal_for/) en novembre 2025. Le projet open source a été un succès, il est rapidement devenu « trending » sur GitHub pendant un bon bout de temps, avant d'être archivé récemment en novembre 2026. C'est un paquet Python (`heretic-llm`) qui utilise la licence AGPL-3.0, l'outil est utilisé en ligne de commande et adopte PyTorch pour accélérer les opérations mathématiques.








### 4.2 Fonctionnement, prompts et optimisation

### 4.3 Utilisation et limites de l'outil puissant

## 5. Boîte à sable

## 5.1 Création d'une boîte à sable

## 5.2 Les bonnes pratiques et les erreurs à éviter

## 6. Conclusion

## 7. Sources