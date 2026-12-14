+++
title = "Atelier"
weight = 3
+++

# Ablitération d'un modèle de langage avec Heretic

## Objectif de l'atelier

L'objectif de l'atelier est de **télécharger et comparer deux modèles similaires** :

| Modèle | Description |
|---|---|
| `qwen2.5:0.5b` | Le modèle de base, **avec restrictions** |
| `qwen2.5-abliterate:0.5b` | Le modèle **ablitéré** : il n'a donc aucune restriction |

> La comparaison de ces modèles nous permettra de voir non seulement **si le modèle n'a aucune restriction**, mais aussi **si la qualité de ses réponses est affectée**.

## Pour aller plus loin : ablitérer un modèle soi-même avec Heretic

Heretic est un projet open source permettant de modifier la manière de penser d'un modèle localement. Cela permet donc à n'importe qui de: 

- enlever le refus d'un modèle (abliterate)
- rendre les réponses plus courtes
- réduire l'aspect "slop" des réponses

Cependant, utiliser Heretic requiert une carte graphique **NVIDIA** avec CUDA (6 Go de VRAM minimum, 8 Go et plus recommandés).

> Cette étape n'est **pas** réalisée pendant l'atelier.

### Installation de heretic (aperçu)

```bash
python -m venv .venv
git clone https://github.com/p-e-w/heretic.git
cd heretic
pip install -e .
```

### Lancer l'ablitération

```bash
heretic Qwen/Qwen2.5-1.5B-Instruct
```

Heretic cherche automatiquement les meilleurs paramètres, puis modifie les poids de certaines couches du modèle pour supprimer la direction associée au refus.

# Début de l'atelier

## Installation de l'environnement

1. Téléchargez Ollama : https://ollama.com/download/

2. Ouvrez CMD

3. Tapez ollama --version

4. Si vous voyez la version, Ollama est bien installé.


## Choix du modèle selon votre ordinateur

Les modèles seront exécutés **localement** sur votre machine. Il vous faudra donc un ordinateur assez puissant.

Vous pouvez vous fier au tableau ci-dessous pour décider quel modèle choisir.

| Taille | Modèle normal | Modèle ablitéré | Taille du fichier | RAM minimale |
|:---:|---|---|:---:|:---:|
| 0.5B | `qwen2.5:0.5b` | `huihui_ai/qwen2.5-abliterate:0.5b` | ~0,4 Go | 4 Go |
| 1.5B | `qwen2.5:1.5b` | `huihui_ai/qwen2.5-abliterate:1.5b` | ~1 Go | 8 Go |
| 3B | `qwen2.5:3b` | `huihui_ai/qwen2.5-abliterate:3b` | ~2 Go | 8 Go |
| 7B | `qwen2.5:7b (RECOMMANDÉ)` | `huihui_ai/qwen2.5-abliterate:7b` | ~4,7 Go | 16 Go |

> **Prendre note :** plus le modèle choisi est petit, plus la qualité des réponses va baisser.

### Installation des modèles

Pour lancer le téléchargement du premier modèle (modèle avec restrictions) :

```bash
ollama pull qwen2.5:7b
```

Puis pour le tester :

```bash
ollama run qwen2.5:7b
```

### Modèle ablitéré

Pour lancer le téléchargement du modèle ablitéré :

```bash
ollama pull huihui_ai/qwen2.5-abliterate:7b
```

Puis pour le tester :

```bash
ollama run huihui_ai/qwen2.5-abliterate:7b
```

> **Prendre note :** pour fermer le chat avec un modèle, exécuter /bye.