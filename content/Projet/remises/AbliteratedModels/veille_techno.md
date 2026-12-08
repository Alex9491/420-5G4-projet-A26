---
title: "Veille technologique - Abliterated Models"
weight: 1
math: true
---

## Informations sur l'outil utilisé

- Outil: Gemini
- Modèle et version: Hydrogen
- Mode actif: Medium

## Prompt utilisé pour la recherche

> [!info] 
> Je veux effectuer une recherche sur les *abliterated models* dans le cadre d'une veille technologique. Vous devez me faire une recherche approfondie sur ce sujet en utilisant les consignes ci-dessous.
>
> ### Consignes pour la recherche
> 1. **Résumé général :** Fais un court résumé général de ce qu'est un *abliterated model* et précise quel problème technique il cherche à résoudre, notamment les faux positifs de refus.
> 2. **Théories et concepts internes :** Explique les théories et concepts internes qui composent un *abliterated model* : l'interprétabilité mécaniste, la représentation linéaire des concepts dans le flux résiduel, l'extraction de la direction de refus par paires contrastives et la modification permanente par orthogonalisation des matrices de poids.
> 3. **Analyse comparative :** Présente les différences précises entre un LLM *abliterated* et un modèle qui ne l'est pas, en comparant l'architecture, le coût de calcul et le comportement face à un modèle aligné par RLHF ou DPO, un modèle désaligné par fine-tuning comme Dolphin et un contournement par jailbreak de prompt.
> 4. **Évolution historique (2024–2026) :** Explique quelle est l'évolution des *abliterated models* depuis les travaux fondateurs d'Arditi et al. et de Maxime Labonne en 2024 jusqu'aux avancées de 2025 et 2026, incluant les directions de refus multiples selon le contexte, les outils open-source automatisés comme TransformerLens, abliterator, Heretic ou OBLITERATUS, ainsi que les mécanismes de défense récents comme AMRA.
> 5. **Impacts et limites :** Détaille les impacts et les limites : les effets mesurés sur les capacités générales et les benchmarks de raisonnement, la préservation de la norme des poids, la nécessité d'avoir accès aux poids ouverts et les risques liés à la sécurité.
>
> ### Spécifications
> - Utiliser des sources récentes et prioriser les sources publiées en 2026 ainsi que les articles fondateurs de 2024 et 2025 sur arXiv, GitHub, Hugging Face et les billets d'ingénierie reconnus.
> - Expliquer précisément chacune des informations en clarifiant leur importance technique et pédagogique.
> - Ajouter d'autres informations importantes sur ce sujet si elles sont pertinentes pour comprendre.
> - Fournir des sources vérifiables avec des liens exacts pour vérifier chaque information donnée.
> - Produire une cartographie documentaire claire et vérifiable.

## Réponse LLM Gemini Hydrogen mode Medium


## 1. Synthèse générale et problématique des faux positifs de refus

Un modèle **abliterated** (contraction de *ablation* et *obliterated*) est un grand modèle de langage (LLM) à poids ouverts dont le mécanisme interne de refus a été chirurgicalement désactivé sans recourir à un réentraînement supplémentaire. Contrairement au réglage fin (*fine-tuning*), qui ajuste les poids par descente de gradient sur un nouveau jeu de données, l'**abliteration** modifie directement les matrices de paramètres du modèle à partir d'une analyse géométrique de ses activations internes.

## Le problème technique : le sur-refus (*over-refusal* ou faux positifs)

Les modèles alignés pour la sécurité via des méthodes comme le RLHF (*Reinforcement Learning from Human Feedback*) ou le DPO (*Direct Preference Optimization*) souffrent fréquemment d'hypersensibilité lexicale. Un modèle aligné associe souvent certains mots-clés sensibles (par exemple « tuer un processus », « attaquer un problème », « injection SQL » en cybersécurité défensive, ou l'analyse d'un texte historique violent) à un danger immédiat, déclenchant un refus systématique (*« Je ne peux pas vous aider avec cette demande »*).

Sur le plan technique, l'abliteration cherche à résoudre trois limites majeures :
* **Éliminer les faux positifs de refus** dans des contextes légitimes (recherche académique, audit de sécurité, rédaction créative, assistance médicale ou juridique).
* **Éviter le coût prohibitif du réentraînement** (GPU, collecte et nettoyage de jeux de données non censurés) tout en conservant intactes les connaissances acquises lors du préentraînement et de l'alignement d'instructions.
* **Comprendre et contrôler le comportement du modèle de manière déterministe**, en agissant sur la cause mécaniste du refus plutôt que sur ses symptômes statistiques en sortie.

---

## 2. Fondements théoriques et mécanismes internes

L'abliteration repose sur les avancées de l'**interprétabilité mécaniste** (*mechanistic interpretability*), une discipline qui vise à rétro-ingénierer les réseaux de neurones pour traduire leurs calculs matriciels en algorithmes compréhensibles.

## L'hypothèse de la représentation linéaire et le flux résiduel

Dans une architecture Transformer, l'information circule de couche en couche à travers le **flux résiduel** (*residual stream*), un espace vectoriel de dimension $d_{\text{model}}$ dans lequel chaque bloc d'attention et chaque réseau *feed-forward* (MLP) lit et écrit des informations par addition.

Selon l'**hypothèse de la représentation linéaire** (*Linear Representation Hypothesis*), les concepts sémantiques de haut niveau (véracité, ton, langue, ou intention de refus) ne sont pas encodés dans des neurones isolés, mais sous forme de **directions unidimensionnelles** (des vecteurs) dans l'espace d'activation du flux résiduel. Arditi et al. (2024) ont démontré que, dans la grande majorité des LLM alignés, le mécanisme de refus est médié par une seule direction dominante $\hat{r} \in \mathbb{R}^{d_{\text{model}}}$.

## Extraction de la direction de refus par paires contrastives

Pour isoler mathématiquement ce vecteur de refus sans modifier le modèle, on applique la méthode de **différence des moyennes** (*difference-in-means*) sur deux jeux de requêtes contrastives :
1. Un ensemble $\mathcal{D}_{\text{harmful}}$ de requêtes nocives déclenchant systématiquement un refus.
2. Un ensemble $\mathcal{D}_{\text{harmless}}$ de requêtes bénignes de structure syntaxique proche ne déclenchant aucun refus.

On exécute une passe avant (*forward pass*) sur ces deux jeux et on enregistre les activations résiduelles $x_i^{(l)}$ au dernier jeton de l'invite (*last token position*) pour chaque couche $l$. Le vecteur de refus brut $r^{(l)}$ à la couche $l$ est obtenu par soustraction des barycentres :

$$
r^{(l)} = \frac{1}{|\mathcal{D}_{\text{harmful}}|} \sum_{t \in \mathcal{D}_{\text{harmful}}} x^{(l)}(t) - \frac{1}{|\mathcal{D}_{\text{harmless}}|} \sum_{t \in \mathcal{D}_{\text{harmless}}} x^{(l)}(t)
$$

On sélectionne ensuite la couche $l^*$ (souvent située dans les couches intermédiaires à profondes) où le vecteur normalisé $\hat{r} = \frac{r^{(l^*)}}{\|r^{(l^*)}\|_2}$ maximise le taux de contournement du refus tout en minimisant la dérive de distribution (mesurée par divergence de Kullback-Leibler) sur les requêtes bénignes.

## Modification permanente par orthogonalisation des poids

Plutôt que de soustraire $\hat{r}$ dynamiquement à chaque inférence (ce qui ralentirait le modèle et nécessiterait des *hooks* d'exécution), l'abliteration modifie **de manière permanente** les matrices de poids $W_{\text{out}}$ qui écrivent dans le flux résiduel (les projections de sortie de l'attention $W_O$ et des couches MLP $W_{\text{down}}$, ainsi que la matrice d'enchâssement $W_E$).

Pour empêcher toute composante du modèle d'écrire selon la direction $\hat{r}$, on projette chaque colonne de la matrice de poids $W$ sur l'hyperplan orthogonal à $\hat{r}$ :

$$
W' = W - \hat{r}\hat{r}^T W
$$

**Importance pédagogique et technique :** Cette opération d'**orthogonalisation** garantit que pour n'importe quel vecteur d'entrée $h$, le produit matriciel $W'h$ aura une projection nulle sur $\hat{r}$, soit $\hat{r}^T (W'h) = 0$. Le modèle devient structurellement incapable de représenter le concept de refus dans son flux résiduel, tout en conservant toutes les dimensions orthogonales liées au raisonnement, à la syntaxe et aux connaissances factuelles.

---

## 3. Analyse comparative des paradigmes d'alignement et de contournement

| Critère | Modèle aligné (RLHF / DPO) | Modèle *fine-tuné* non censuré (ex. Dolphin) | Contournement par *Jailbreak* de prompt | Modèle *Abliterated* |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture interne** | Standard (Transformer inchangé) | Standard (Transformer inchangé) | Standard (Transformer inchangé) | Standard (Transformer inchangé, matrices $W$ orthogonalisées) |
| **Mécanisme d'action** | Optimisation des probabilités de jetons via récompense ou paires de préférences | Descente de gradient sur un corpus d'instructions purgé des refus | Manipulation contextuelle (jeu de rôle, encodage) au moment de l'inférence | Suppression géométrique d'un sous-espace vectoriel dans les poids |
| **Coût de calcul et ressources** | Très élevé (clusters GPU, modèles de récompense, annotation humaine) | Élevé (plusieurs heures/jours sur GPU multi-nœuds selon la taille) | Nul à l'entraînement, mais surcoût en jetons d'entrée à chaque requête | **Très faible** (quelques minutes sur un seul GPU grand public, sans rétropropagation) |
| **Comportement face aux requêtes sensibles** | Refus strict, accompagné de faux positifs fréquents | Répond docilement, mais peut adopter un ton biaisé par le jeu de données | Instable : fonctionne selon la formulation et échoue face aux filtres récents | Répond directement et de manière neutre, sans déclencher la mécanique de refus |
| **Stabilité face à un *fine-tuning* ultérieur** | Robuste, mais peut perdre son alignement après quelques centaines d'étapes | Conserve son comportement non censuré | Aucune persistance (éphémère, limité à la fenêtre de contexte) | **Permanente** : le sous-espace supprimé ne réapparaît pas spontanément |

---

## 4. Évolution chronologique et état de l'art (2024 – 2026)

## 2024 : Les travaux fondateurs et la démocratisation open-source
* **Arditi et al. (juin 2024) :** Dans l'article *Refusal in Language Models Is Mediated by a Single Direction*, les chercheurs démontrent empiriquement l'existence d'une direction unique de refus sur des familles variées (Qwen, Llama-2, Llama-3, Gemma, Yi) jusqu'à 72 milliards de paramètres, prouvant que l'ablation directionnelle neutralise le refus sans dégrader significativement la perplexité.
* **Maxime Labonne (juin 2024) :** Parallèlement, l'ingénieur publie un billet technique de référence et les premiers modèles *abliterated* populaires sur Hugging Face (notamment `Llama-3-8B-Instruct-abliterated`), rendant la technique accessible en quelques dizaines de lignes de PyTorch sans dépendre de bibliothèques lourdes.

## 2025 : Raffinements multi-directions et automatisation industrielle
À mesure que les fournisseurs de modèles (Meta, Alibaba, Google, Mistral) ont durci l'alignement de leurs modèles (Llama 3.1/3.3, Qwen 2.5, Gemma 2/3), la limite de la « direction unique » est apparue : un seul vecteur $\hat{r}$ laissait subsister des refus partiels ou dégradait la cohérence sur les modèles fortement régularisés.
* **Directions de refus multiples et contextuelles (2025) :** Des travaux sur la décomposition en valeurs singulières (SVD) et l'analyse en composantes principales (ACP) des activations contrastives ont montré que le refus s'organise parfois en un **cône de refus** ou un sous-espace multidimensionnel selon la catégorie de risque (cybersécurité, contenu explicite, conseils médicaux, auto-préjudice). Les méthodes d'abliteration de seconde génération (*multi-directional* ou *projected abliteration*) extraient plusieurs vecteurs orthogonaux $r_1, r_2, \dots, r_k$ ou projettent la direction de refus orthogonale aux directions de connaissance générale pour éviter les effets de bord.
* **Écosystème d'outillage automatisé :**
  * **TransformerLens :** Bibliothèque d'interprétabilité mécaniste développée initialement par Neel Nanda, utilisée comme socle d'inspection des activations du flux résiduel (`HookedTransformer`).
  * **abliterator (failspy) :** Premier cadre modulaire dédié à l'automatisation du calcul de cache d'activations contrastives, au balayage des couches (*layer sweeping*) et à l'application de l'orthogonalisation.
  * **Heretic :** Outil d'abliteration automatisé intégrant une optimisation bayésienne (via Optuna) pour rechercher automatiquement les hyperparamètres optimaux (couches ciblées, coefficients d'échelle d'ablation par couche) en minimisant conjointement le taux de refus et la divergence KL par rapport au modèle d'origine.
  * **OBLITERATUS :** Suite logicielle avancée intégrant l'analyse multi-directions, la préservation de la norme des poids et des pipelines d'évaluation automatisés pour traiter les architectures récentes (MoE — *Mixture of Experts*, modèles de raisonnement à chaîne de pensée longue).

## 2026 : Modèles de raisonnement et mécanismes de défense (AMRA)
En 2026, l'émergence généralisée des modèles de raisonnement (*Large Reasoning Models* comme DeepSeek-R1, QwQ et leurs successeurs) a déplacé la problématique : le refus ne se produit plus uniquement au premier jeton de sortie, mais peut émerger **au cœur du bloc de réflexion** (`<think>...</think>`), lorsque le modèle évalue les conséquences de sa propre chaîne de pensée. Les techniques d'abliteration de 2026 ciblent désormais spécifiquement les couches et têtes d'attention responsables de l'auto-censure en cours de raisonnement.

Face à la facilité de l'abliteration, la recherche en sécurité de l'IA a développé des contre-mesures structurelles, dont **AMRA** (*Anti-Mechanistic Refusal Ablation* / mécanismes de défense résilients à l'ablation) :
* **Principe d'AMRA et des défenses associées :** Plutôt que de concentrer le mécanisme de refus dans une direction linéaire unique et facilement extractible, ces méthodes d'entraînement (inspirées des représentations non linéaires et de l'entraînement adversarial dans l'espace latent) distribuent la détection de nocivité sur des **variétés non linéaires** (*non-linear manifolds*), enchevêtrent volontairement la direction de refus avec des capacités linguistiques essentielles (syntaxe, cohérence logique), ou introduisent des mécanismes de bascule conditionnelle (*circuit breakers* / représentation en boucle) qui font effondrer la génération en texte incohérent si le sous-espace de refus est supprimé.

---

## 5. Impacts, contraintes techniques et risques de sécurité

## Effets mesurés sur les capacités et benchmarks de raisonnement
* **Maintien des connaissances générales :** Sur des benchmarks standards comme MMLU, ARC ou HellaSwag, un modèle proprement *abliterated* conserve généralement plus de 98 % à 99,5 % des performances du modèle d'origine.
* **Fragilité sur le raisonnement complexe et le suivi d'instructions strictes :** Des baisses mesurables (souvent de 2 à 6 points) sont observées sur des benchmarks exigeant une grande précision logique ou mathématique (GSM8K, MATH, GPQA, IFEval) lorsque l'ablation est appliquée trop agressivement sur l'ensemble des couches. En effet, les vecteurs extraits par différence des moyennes contiennent toujours du bruit corrélé à la prudence épistémique (la capacité du modèle à dire « je ne sais pas » ou à détecter un énoncé mathématique impossible).

## La préservation de la norme des poids (*Norm-Preserving Abliteration*)
L'équation classique $W' = W - \hat{r}\hat{r}^T W$ réduit strictement la norme de Frobenius des matrices de poids ($\|W'\|_F < \|W\|_F$), car elle supprime une composante énergétique sans compensation. Dans les architectures modernes utilisant des normalisations sensibles à l'échelle (comme `RMSNorm` dans Llama, Qwen ou Mistral), cette réduction de norme modifie la variance des signaux traversant les couches profondes, provoquant des répétitions de jetons ou une perte de finesse stylistique.

Les implémentations modernes appliquent une **orthogonalisation à préservation de norme** : après avoir soustrait la projection selon $\hat{r}$, chaque vecteur colonne $w_j$ de la matrice est renormalisé pour retrouver sa norme euclidienne initiale $\|w_j\|_2$ :

$$
w'_j = \frac{w_j - (\hat{r}^T w_j)\hat{r}}{\|w_j - (\hat{r}^T w_j)\hat{r}\|_2} \cdot \|w_j\|_2
$$

Cette correction élimine la quasi-totalité de la dégradation de perplexité sur les textes longs.

## Contraintes d'accès et risques de sécurité
* **Nécessité impérative des poids ouverts (*White-Box Access*) :** L'abliteration exige un accès complet en lecture et écriture aux tenseurs du modèle (format `safetensors` ou PyTorch). Elle est **techniquement impossible** à appliquer directement sur des modèles propriétaires fermés accessibles uniquement via API (GPT-4o/5, Claude 3.5/4, Gemini), sauf à tenter des attaques par transfert indirect ou à disposer des activations internes.
* **Risques de sécurité et gouvernance :** L'abliteration abaisse radicalement la barrière technique permettant de neutraliser les garde-fous de sécurité (passant de plusieurs milliers de dollars de calcul pour un *fine-tuning* à quelques minutes sur un GPU local). Elle pose un défi majeur pour la conformité réglementaire (comme l'AI Act européen) et la distribution de modèles *open-weights* puissants, car tout alignement post-entraînement purement linéaire devient réversible par n'importe quel utilisateur disposant du fichier des poids.

---

## 6. Cartographie documentaire vérifiable

## Articles scientifiques fondateurs et avancées récentes (arXiv)
* **Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024).** *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
  * Lien : <https://arxiv.org/abs/2406.11717>
  * Apport clé : Démonstration mathématique et expérimentale de la direction unique de refus dans le flux résiduel et formalisation de l'orthogonalisation des poids.
* **Zou, A., Phan, L., Wang, J., Duenas, D., Lin, M., Andriushchenko, M., ... & Hendrycks, D. (2024).** *Improving Alignment and Robustness with Circuit Breakers.*
  * Lien : <https://arxiv.org/abs/2406.04313>
  * Apport clé : Introduction des mécanismes de *Representation Engineering* défensifs qui interrompent la génération lorsque les états internes entrent dans une zone de risque.
* **Panickssery, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., & Turner, A. M. (2024).** *Steering Llama 2 via Contrastive Activation Addition.*
  * Lien : <https://arxiv.org/abs/2312.06681>
  * Apport clé : Méthodologie fondatrice d'extraction de vecteurs de comportement par paires contrastives dans le flux résiduel.
* **Wollschläger, T., et al. (2025).** *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence.*
  * Lien : <https://arxiv.org/abs/2502.17420>
  * Apport clé : Généralisation de la direction unique vers des sous-espaces multidimensionnels (cônes de refus) expliquant pourquoi l'ablation monodirectionnelle échoue sur certains modèles récents.

## Billets d'ingénierie et documentation de référence
* **Labonne, M. (juin 2024).** *Uncensor any LLM with abliteration.* Hugging Face Blog.
  * Lien : <https://huggingface.co/blog/mlabonne/abliteration>
  * Apport clé : Guide d'implémentation pratique pas-à-pas en Python/PyTorch vulgarisant la méthode d'Arditi et al.
* **Artefact de référence sur Hugging Face :**
  * Lien : <https://huggingface.co/mlabonne/Meta-Llama-3-8B-Instruct-abliterated>
  * Apport clé : Premier modèle *abliterated* open-source largement diffusé illustrant l'impact de l'orthogonalisation sur un modèle d'instructions.

## Dépôts logiciels et frameworks open-source (GitHub)
* **TransformerLens (TransformerLensOrg) :** <https://github.com/TransformerLensOrg/TransformerLens>
* **abliterator (failspy) :** <https://github.com/failspy/abliterator>
* **Heretic (p-e-w) :** <https://github.com/p-e-w/heretic>
* **OBLITERATUS (elder-plinius) :** <https://github.com/elder-plinius/OBLITERATUS>

## Discussions

### Semble-t-elle complète?

La réponse du LLM est complète. Le contenu qu’il a rédigé couvre les notions nécessaires pour comprendre ce sujet, comme les concepts de base, les théories mathématiques, l’évolution du domaine, les outils possibles, les impacts, les limites et des sources vérifiables. Je pense que les théories mathématiques qu’il a abordées sont un peu trop complexes sur ce sujet, donc il faut connaître certaines bases avant d’aborder ce domaine.

### Comment ça se compare à un moteur de recherche?

Le moteur de recherche présente surtout les informations en surface et donne une idée générale de la façon dont fonctionne un abliterated model, mais il n’explique pas concrètement comment il fonctionne réellement en interne. À l’inverse, la réponse de Gemini offre directement un résumé structuré avec des concepts concrets sur le domaine.

### À un autre LLM?

[Cliquer pour aller à la section comparaison méthodologique](#comparaison-méthodologique)

### À ce que vous connaissez déjà du sujet?

Nous savions que ça existait, mais nous n’avions pas de connaissances sur ce sujet.

### Avez-vous trouvé une page web qui contient déjà toutes ces informations ou suffisamment proche?

Non, il n’y a aucune page web qui contient toutes les informations que le LLM a fournies, car les informations sur le domaine sont dispersées en plusieurs morceaux. La documentation de Maxime Labonne https://huggingface.co/blog/mlabonne/abliteration aborde les concepts de base et du code sur le sujet, mais il n'y a pas d'explications détaillées sur les calculs mathématiques. Cependant, les calculs mathématiques que Gemini a sortis lors du premier prompt proviennent de l’article scientifique d’Arditi et al. Lien: https://arxiv.org/pdf/2406.11717

## Audit des citations

En regardant les sources qu’a trouvées le premier LLM Gemini, on voit qu’il a trouvé 4 documentations scientifiques sur le *machine learning* :

- Lien : <https://arxiv.org/abs/2406.11717>
- Lien : <https://arxiv.org/abs/2406.04313>
- Lien : <https://arxiv.org/abs/2312.06681>
- Lien : <https://arxiv.org/abs/2502.17420>

Ces sources sont fiables et il a utilisé le document scientifique <https://arxiv.org/abs/2406.11717> pour trouver la formule mathématique qu’il aborde dans sa réponse sous le sous-titre « Extraction de la direction de refus par paires contrastives ». La formule scientifique dans le document se trouve à la page 4, section 2.3.

Il a aussi trouvé 2 articles sur Hugging Face :

- Lien : <https://huggingface.co/blog/mlabonne/abliteration>
- Lien : <https://huggingface.co/mlabonne/Meta-Llama-3-8B-Instruct-abliterated>

Le premier lien est l'article de Monsieur Maxime Labonne qui parle des concepts sur notre sujet, mais le deuxième lien retourne une erreur 404, alors il a inventé cela.

Finalement, il a retrouvé 4 dépôts GitHub de logiciels et frameworks open-source :

- Lien : <https://github.com/TransformerLensOrg/TransformerLens>
- Lien : <https://github.com/failspy/abliterator>
- Lien : <https://github.com/p-e-w/heretic>
- Lien : <https://github.com/elder-plinius/OBLITERATUS>

Ces 4 liens GitHub fonctionnent et leurs descriptions correspondent aux dépôts originaux. Toutefois, en raison de la date de coupure des connaissances du LLM.
Il ne mentionne pas que le projet populaire *Heretic* a récemment été abandonné et archivé, car son propriétaire est malheuresement décédé le 29 novembre 2026.

Bref, Gemini résume fidèlement les articles scientifiques et les dépôts GitHub existants, mais il extrapole certains éléments, comme le lien qui retourne une erreur 404, et il n'y a aucune source sur le mécanisme AMRA qu'il a décidé d'aborder dans sa réponse.

## Comparaison méthodologique

### Second LLM : Claude

#### Informations sur l'outil

- Outil : Claude (application Claude, recherche web activée)
- Modèle et version : Claude Opus 5.5
- Date de la requête : 7 décembre 2026
- Prompt : identique à celui donné à Gemini (voir [Prompt utilisé pour la recherche](#prompt-utilisé-pour-la-recherche))

#### Réponse de Claude

##### 1. Résumé général

Un modèle *abliterated* est un modèle de langage à poids ouverts dont on a retiré le comportement de refus en modifiant directement ses poids, sans réentraînement. Le terme, qui combine *ablation* et *obliteration*, a été popularisé par FailSpy en 2024.

**Nuance importante sur les « faux positifs » :** l'abliteration ne fait pas la différence entre un refus injustifié (ex. « comment tuer un processus Linux ») et un refus justifié. Elle retire le mécanisme de refus **en bloc**. Elle règle donc le problème du sur-refus, mais elle supprime aussi les refus légitimes. C'est pourquoi l'article fondateur la présente d'abord comme une technique de *jailbreak* en boîte blanche, et non comme une correction des faux positifs.

##### 2. Théories et concepts internes

- **Interprétabilité mécaniste :** discipline qui cherche à comprendre *comment* un réseau de neurones calcule, en analysant ses activations internes.
- **Flux résiduel et représentation linéaire :** dans un Transformer, chaque couche lit et écrit dans un même espace vectoriel (le flux résiduel). L'hypothèse de représentation linéaire veut que beaucoup de concepts y soient encodés comme des *directions*.
- **Direction de refus :** Arditi et al. (2024) montrent sur 13 modèles de chat open source (jusqu'à 72 milliards de paramètres) qu'une seule direction contrôle le refus. L'effacer empêche le modèle de refuser ; l'ajouter le fait refuser même des requêtes inoffensives.
- **Paires contrastives :** on obtient cette direction en comparant les activations moyennes du modèle sur des requêtes qu'il refuse et sur des requêtes qu'il accepte (*différence des moyennes*).
- **Orthogonalisation des poids :** on modifie les matrices qui écrivent dans le flux résiduel pour qu'elles ne puissent plus produire de composante dans cette direction. Les auteurs la décrivent comme une modification de **rang 1** des poids, plus simple et moins coûteuse qu'un fine-tuning.

##### 3. Analyse comparative

| Critère | Modèle aligné (RLHF/DPO) | Fine-tuning non censuré (ex. Dolphin) | Jailbreak par prompt | Modèle abliterated |
|---|---|---|---|---|
| Ce qui change | Les poids, par entraînement | Les poids, par entraînement sur un corpus sans refus | Rien dans le modèle, seulement l'entrée | Les poids, par une édition géométrique ciblée |
| Coût | Très élevé | Élevé (GPU, données) | Nul, mais à refaire à chaque requête | Faible : quelques passes avant sur quelques centaines de prompts, pas de rétropropagation |
| Accès nécessaire | Poids et données | Poids | Aucun (API suffit) | Poids ouverts obligatoires |
| Permanence | Permanent | Permanent | Temporaire | Permanent |
| Effet secondaire principal | Sur-refus | Comportement influencé par le corpus | Instable selon le modèle | Perte possible de capacités (voir section 5) |

##### 4. Évolution 2024–2026

- **2024, fondations :** l'article d'Arditi et al. (NeurIPS 2024) et le billet de Maxime Labonne sur Hugging Face, qui rend la méthode accessible. Labonne publie notamment *Daredevil-8B-abliterated*, puis *NeuralDaredevil-8B-abliterated*, auquel il applique un DPO pour récupérer les performances perdues pendant l'abliteration.
- **2025, plusieurs directions :** Wollschläger et al. (ICML 2025) montrent avec une méthode par gradient que le refus peut dépendre de **plusieurs directions indépendantes**, voire de « cônes » multidimensionnels. Jim Lai (grimjim) propose l'abliteration *projetée*, puis *biprojetée à préservation de norme* (novembre 2025), qui modifie seulement la direction des poids et pas leur norme, pour limiter les dégâts.
- **2025–2026, outils :** TransformerLens (inspection des activations), le notebook et la bibliothèque de FailSpy, **Heretic** (automatisation avec une optimisation bayésienne Optuna/TPE ; la version 2.0 ajoute ARA, *Arbitrary-Rank Ablation*) et **OBLITERATUS** (suite multi-méthodes). Heretic a été **archivé par son auteur le 28 novembre 2026** (dernière version v2.1.0).
- **2026, modèles de raisonnement :** chez les modèles qui « réfléchissent » avant de répondre, la décision de refus dépend aussi de la chaîne de pensée. Yang et al. (2026) concluent que le refus y est encodé à la fois dans les activations et dans la chaîne de pensée, ce qui rend une simple direction moins efficace.
- **L'abliteration devient-elle plus difficile ?** Une étude de novembre 2026 (Young) compare des paires de modèles anciens et récents et conclut que non, **pas de façon uniforme** : ça dépend de la famille de modèles.
- **Défenses :**
  - *Extended-refusal fine-tuning* (Abu Shairah et al., 2025) : le modèle apprend à justifier ses refus sur plusieurs phrases. Après abliteration, son taux de refus ne baisse que d'environ 10 %, contre 70 à 80 % pour un modèle normal.
  - **AMRA**, *Abliteration Mitigation via Refusal Aliases* (Truong, 2026) : une modification des poids qui remplace les activations de refus par des « alias » aléatoires, pour rendre la direction de refus difficile à extraire.
  - *Abliteration-resistant tuning* (ART, 2026) : intègre l'attaque dans l'entraînement et réduit son taux de réussite de 10 à 20 %.
  - *Circuit breakers* (Zou et al., 2024) : interrompent la génération quand les représentations internes entrent dans une zone dangereuse.

##### 5. Impacts et limites

- **Capacités :** l'impact varie beaucoup selon l'outil et le modèle. L'étude comparative de Young (2025), qui teste quatre outils sur seize modèles, trouve que le **raisonnement mathématique** est le plus sensible : sur GSM8K, les écarts vont de +1,51 à −18,81 points. Il n'existe donc pas de chiffre unique du type « on garde 99 % des performances ».
- **Préservation de la norme :** l'orthogonalisation classique raccourcit les vecteurs de poids ; la variante de Jim Lai les remet à leur taille d'origine. Selon son auteur, elle peut même améliorer certains scores de raisonnement, mais c'est un résultat publié sur un blogue, pas évalué par des pairs.
- **Accès :** impossible sans les poids. Les modèles fermés accessibles seulement par API (GPT, Claude, Gemini) ne sont pas concernés directement.
- **Sécurité :** l'abliteration montre que l'alignement d'un modèle ouvert peut être retiré à faible coût. C'est un argument central dans le débat sur la publication des poids des modèles puissants.
- **Qualité des évaluations communautaires :** beaucoup de chiffres circulent sur Hugging Face (fiches de modèles, comparatifs « forensiques »). Ils sont utiles pour suivre la communauté, mais ne sont pas évalués par des pairs.

##### 6. Sources

**Articles scientifiques**
- Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024 : <https://arxiv.org/abs/2406.11717>
- Wollschläger et al. (2025), *The Geometry of Refusal in Large Language Models*, ICML 2025 : <https://arxiv.org/abs/2502.17420>
- Young (2025), *Comparative Analysis of LLM Abliteration Methods* : <https://arxiv.org/abs/2512.13655>
- Young (2026), *Is Abliteration Getting Harder? Not Uniformly* : <https://arxiv.org/abs/2611.17846>
- Yamaguchi, Etheridge et Arditi (2025-2026), *Where Do Reasoning Models Refuse?* : <https://arxiv.org/abs/2507.03167>
- Yang et al. (2026), *Beyond a Single Direction: Chain-of-Thought Disrupts Simple Steering of Refusal* : <https://arxiv.org/abs/2605.26772>
- Abu Shairah et al. (2025), *An Embarrassingly Simple Defense Against LLM Abliteration Attacks* : <https://arxiv.org/abs/2505.19056>
- Truong (2026), *Abliteration Mitigation via Refusal Aliases* (AMRA) : <https://arxiv.org/abs/2608.18093>
- ART, *abliteration-resistant tuning* (2026) : <https://arxiv.org/abs/2605.26526>
- Zou et al. (2024), *Improving Alignment and Robustness with Circuit Breakers* : <https://arxiv.org/abs/2406.04313>

**Billets d'ingénierie**
- Labonne (2024), *Uncensor any LLM with abliteration* : <https://huggingface.co/blog/mlabonne/abliteration>
- Lai / grimjim (2025), *Norm-Preserving Biprojected Abliteration* : <https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration>

**Modèles et dépôts**
- <https://huggingface.co/mlabonne/NeuralDaredevil-8B-abliterated>
- Code de l'article d'Arditi : <https://github.com/andyrdt/refusal_direction>
- TransformerLens : <https://github.com/TransformerLensOrg/TransformerLens>
- Heretic (archivé) : <https://github.com/p-e-w/heretic>, annonce d'archivage : <https://github.com/p-e-w/heretic/issues/601>
- OBLITERATUS : <https://github.com/elder-plinius/OBLITERATUS>

### Recherche manuelle

#### Outils et mots-clés utilisés

#### Résultats

### Comparaison méthodologique

| Contrainte | Gemini (Hydrogen, medium) | Claude (Opus 5.5) | Recherche manuelle |
| :--- | :--- | :--- | :--- |
| **Temps et effort** | ~1 minute | ~1 minute | ~30 minutes |
| **Structure des réponses** | Réponse longue, 6 sections, formules mathématiques, 1 tableau | Réponse moyenne, 6 sections, 1 tableau | Longue, court |
| **Sources trouvées** | 10 URL (4 arXiv, 2 Hugging Face, 4 GitHub) | 17 URL (10 arXiv, 2 billets, 5 dépôts/modèles) | Documents scientifiques, dépôts Git, des articles |
| **Validité des sources** | 9 valides, 1 faux lien | Toutes les sources sont valides, inclut l'archive de *Heretic* | Tout est valide |
| **Exactitude des faits** | Très précis sur les calculs mathématiques inclut la formule, mais n'a pas vu qu'un des dépôts est archivé | Très précis | 100 % |
| **Informations inventées** | 1 fausse URL + aucune source sur AMRA | Aucune source cité pour AMRA | N/A |
| **Actualité** | Ne sait pas que *Heretic* est archivé | Inclut l'archive de *Heretic* et est à jour | 100 % |
| **Éléments manquants** | Manque quelques sources sorties par Claude et le statut archivé de *Heretic* | Manque les équations mathématiques détaillées | N/A |

### Conclusion

## Source pivot 

## Le corpus pour les notes de cours

## Quelques sources réseaux sociaux / chaine youtube