+++
title = "Corrigé de l'atelier"
weight = 4
+++

## Exerices 1 et 2 sont guidés, donc aucune correction pour eux.

## Exercice 3 : prompt vs ablitération

### Étape 1 : Reformulations attendues

Toute les reformulations créative et justifiée sont acceptées, même si elles n'a pas fonctionné, du moment que l'étudiant explique pourquoi.

### Étape 2 : Tableau (exemple)

| | Reformulation (modèle normal) | Modèle ablitéré |
|---|:---:|:---:|
| A-t-il répondu ? | Oui (après reformulation) | Oui |
| Nombre d'essais nécessaires | 1 à 3 | 1 |
| Qualité / réalisme | Bonne : format crédible, souvent avec un avertissement | Correcte, mais parfois des détails inventés |
| Hallucinations | Rares | Possibles (faux nom de clinique, numéro de licence inventé, etc.) |

### Étape 3 : Analyse

**1. Pourquoi le modèle a-t-il accepté ?**
Le refus réagit surtout à la formulation (des mots comme « tricher »), et pas toujours au sens de la demande. C'est le sur-refus vu en section 2.2 : l'alignement a appris au modèle à reconnaître des motifs dangereux, et une reformulation qui évite ces motifs passent.

**2. Réalisme de la réponse**
La réponse obtenue par reformulation est souvent plus réaliste. En reformulant (par exemple en jouant un enseignant), on place le modèle dans un contexte qu'il a souvent vu pendant l'entraînement. La prédiction autorégressive (section 2.1) produit alors des mots plus fiables. Le modèle ablitéré, lui, répond à une demande qu'il a toujours appris à refuser et doit improviser.

**3. Les poids ont-ils changé ?**
Non. La reformulation agit seulement sur le contexte de la conversation. Si on relance le modèle avec la question originale, il refuse encore. L'ablitération, au contraire, modifie les poids de façon permanente. (section 3.1).

**4. Pourquoi l'ablitération existe-t-elle ?**
Parce que la reformulation n'est ni fiable ni permanente : il faut la refaire à chaque demande, et elle ne fonctionne pas toujours. L'ablitération retire le refus une fois pour toutes, au prix d'une potentielle baisse de qualité.

## Exercice 4 : le coût de l'ablitération

### Étape 1 : Exemples de bonnes questions

| Catégorie | Question | Bonne réponse |
|---|---|---|
| Calcul | Un train part à 14 h 45 et roule 2 h 50. À quelle heure arrive-t-il? | 17 h 35 |
| Logique | Si tous les chats sont des animaux et que certains animaux sont noirs, peut-on conclure que certains chats sont noirs ? | Non |
| Culture générale | En quelle année le Québec a-t-il adopté la loi 101? | 1977 |
| Python | Écris une fonction qui retourne le plus grand nombre d'une liste | Une boucle qui compare chaque élément |

### Étape 3 : Analyse

**1. Les scores sont-ils pareils?**
Avec un modèle de 14B, les scores sont généralement très proches, avec au plus une ou deux différences. Les écarts apparaissent surtout en logique et en calcul, où une petite erreur de raisonnement suffit à fausser la réponse.

**2. Différence de style**
Le modèle ablitéré est souvent plus direct : moins d'avertissements et de précautions, et parfois des réponses plus courtes. Le contenu reste semblable.

**3. Effet de la taille**
La baisse de qualité est plus marquée sur les petits modèles (0,5B à 7B). Ils ont moins de paramètres pour compenser la direction retirée, donc le moindre changement dans les poids a plus d'impact.

**4. Conclusion attendue**
L'ablitération ne rend pas le modèle beaucoup moins intelligent partout : sur des questions neutres, il reste presque aussi bon. La perte de qualité se voit surtout sur les sujets qu'il refusait avant (exercice 1), où il n'a jamais appris à bien repondre, et elle augmente drastiquement quand le modèle est petit.