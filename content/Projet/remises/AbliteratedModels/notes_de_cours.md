+++
title = "Notes de cours"
weight = 2
+++

## 1. Introduction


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

### 3.3 Effets et limites

Reduction du qualité
Changement d'opinion de valeur

### 3.4 Enjeux éthiques et légaux

### 3.5 Cas d'utilisation

Cyber securité

## 4. Heretic

### 4.1 C'est quoi Heretic?

### 4.2 Exemple et utilisation

### 4.3 (Inclure effets et limites???)

## 5. Boîte à sable

## 5.1 Création d'une boîte à sable

## 5.2 Les bonnes pratiques et les erreurs à éviter

## 6. Conclusion

## 7. Sources