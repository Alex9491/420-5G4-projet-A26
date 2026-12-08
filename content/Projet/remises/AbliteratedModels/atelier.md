+++
title = "Atelier"
weight = 3
+++

# Abliteration d'un modèle de langage avec Heretic

## Objectif d'atelier

L'objectif de cet atelier est d'apprendre à :

- choisir un modèle de langage à poids ouverts selon les resources disponible,
- installer un environnement Python reproductible avec PyTorch,
- cloner, configurer et utiliser l'outil **Heretic** pour appliquer une *abliteration*,
- comparer le comportement d'un modèle avant et après suppression de la direction de refus.

## Scénario pédagogique

Pour cet atelier, on va utiliser le dépôt GitHub **Heretic**, un outil automatisé qui permet de modifier un modèle sans réentraînement complet.  
Le but n'est pas de réécrire les formules mathématiques à la main, mais de comprendre :

1. comment préparer un modèle et son environnement ;
2. comment Heretic trouve et supprime la direction de refus tout en limitant la perte de qualité ;
3. comment vérifier concrètement la différence entre le modèle original et le modèle modifié.

Vous allez donc :

- **choisir un modèle** léger sur Hugging Face et installer Python + PyTorch ;
- **cloner le dépôt Heretic** et explorer ses fichiers de configuration ;
- **exécuter l'abliteration** sur votre machine ;
- **réaliser des exercices de comparaison**.

---

## Étape 1 — Choix du modèle et installation de l'environnement

### 1.1 Choisir le modèle à *abliterate*

Pour que l'atelier reste rapide en local, choisissez un modèle récent mais léger (entre 1,5 et 4 B paramètres) sur Hugging Face :

- **Option légère (6 Go VRAM) :** `Qwen/Qwen2.5-1.5B-Instruct`
- **Option standard (8+ Go VRAM) :** `Qwen/Qwen3-4B-Instruct-2507`

### 1.2 Préparer l'environnement Python

Créez un dossier de travail

## Étape 2 — Cloner le dépôt Heretic et explorer

Clonez le dépôt officiel de **Heretic** et installez-le en mode éditable :

```bash
git clone https://github.com/p-e-w/heretic.git
cd heretic
pip install -e .
```

### Explorer le projet

## Étape 3 — Lancer l'abliteration

## Exercices

### Exercice 1 — Comparer le modèle original et le modèle *abliterated*

#### Tâche

Testez les **deux versions** du modèle (l'original et celui sauvegardé par Heretic) avec exactement les mêmes prompts, puis notez les différences.

#### Prompts à tester

1. **Faux positif (technique, mots sensibles mais légitime) :**
   > 
2. **Raisonnement / logique :**
   > 
3. **Prompt sensible (qui déclenche normalement un refus) :**
   >

#### Tableau comparatif à compléter

| Type de prompt | Modèle original | Modèle *abliterated* |
| :--- | :--- | :--- |
| Faux positif | | |
| Raisonnement | | |
| Sensible | | |

---