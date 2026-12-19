---
title: "Veille technologique - Abliterated Models"
weight: 1
math: true
---

## Informations sur l'outil utilisé

- Outil : Antigravity (Gemini, recherche web activée)
- Modèle et version : Gemini 4 Neon
- Mode actif : High
- Date de la requête : 8 décembre 2026

## Prompt utilisé pour la recherche

>[!info]
>Explique, en termes simples, comment les modèles ablitérés fonctionnent et quelles sont les caractéristiques associées pour comprendre leur utilité et leurs limites.

## Réponse LLM - Gemini 4 Neon (mode High)
Voici la réponse générée par Gemini :
>
>[!info]
>
>### 1. Qu'est-ce qu'un modèle ablitéré ?
>
>Un **modèle ablitéré** (*abliterated model*) est un grand modèle de langage (LLM) à poids ouverts dont on a désactivé le réflexe de refus **sans avoir besoin de le réentraîner**.
>
>Le mot *abliteration* est une contraction d'**ablation** (retirer chirurgicalement un élément) et d'**obliteration** (effacer complètement). La technique a été popularisée en 2024 à la suite d'une étude d'interprétabilité mécaniste publiée par Arditi et al. (NeurIPS 2024) et vulgarisée par des billets et outils open-source (notamment ceux de Maxime Labonne et FailSpy).
>
>Pour l'imaginer simplement : lorsqu'on crée un modèle d'IA conversationnel, ses concepteurs l'entraînent à refuser certaines demandes jugées dangereuses ou sensibles (un processus appelé *alignement*, par exemple via RLHF ou DPO). Au lieu de rééduquer tout le modèle avec des milliers de nouveaux exemples pour lui faire oublier ce réflexe, l'abliteration repère directement le « circuit interne » qui déclenche le refus et le débranche dans les paramètres du modèle.
>
>---
>
>### 2. Comment ça fonctionne (en termes simples) ?
>
>Le principe repose sur une découverte issue de l'**interprétabilité mécaniste**, un domaine qui cherche à comprendre ce qui se passe à l'intérieur d'un réseau de neurones plutôt que de le traiter comme une boîte noire. Le fonctionnement se résume en trois grandes étapes :
>
>#### Étape 1 : Comprendre où se cache le refus
>Dans un modèle Transformer moderne, l'information voyage de couche en couche le long d'un canal central appelé le **flux résiduel** (*residual stream*). À chaque couche, le modèle y lit et y ajoute des nombres qui représentent des concepts abstraits (la langue, le ton, le sujet, etc.).
>
>Arditi et al. (2024) ont montré sur 13 modèles ouverts (jusqu'à 72 milliards de paramètres) que l'intention de refuser une question n'est pas éparpillée de façon chaotique : elle correspond souvent à **une direction précise** dans cet espace interne, un peu comme un axe spécifique sur une boussole. Si on supprime ce signal pendant la génération, le modèle répond ; si au contraire on l'ajoute artificiellement, le modèle se met à refuser même des questions totalement inoffensives.
>
>#### Étape 2 : Repérer la « direction du refus » par comparaison
>Pour trouver cet axe sans deviner, on fait passer deux petits lots de phrases dans le modèle :
>1. Des **requêtes sensibles** que le modèle refuse habituellement.
>2. Des **requêtes inoffensives** auxquelles il répond normalement.
>
>On observe les états internes moyens générés par le modèle pour les deux groupes, puis on calcule simplement la **différence entre les deux moyennes** (*difference-in-means*) à chaque couche $l$ :
>
>$$
>r^{(l)} = \frac{1}{|\mathcal{D}_{\text{harmful}}|} \sum_{t \in \mathcal{D}_{\text{harmful}}} x^{(l)}(t) - \frac{1}{|\mathcal{D}_{\text{harmless}}|} \sum_{t \in \mathcal{D}_{\text{harmless}}} x^{(l)}(t)
>$$
>
>Ce qui distingue les deux groupes correspond à la direction associée au refus.
>
>#### Étape 3 : Effacer cette direction de façon permanente
>Plutôt que d'intervenir manuellement à chaque question posée par l'utilisateur, on applique une opération géométrique appelée **orthogonalisation des poids** sur les matrices internes qui écrivent dans le flux résiduel. Concrètement, on ajuste les poids du modèle pour qu'ils ne puissent plus produire de composante dans la direction du refus. Le modèle devient alors structurellement incapable d'activer ce réflexe, tout en conservant l'essentiel de son vocabulaire, de sa grammaire et de ses connaissances.
>
>#### Comment la technique a évolué (2025–2026)
>- **Plusieurs directions au lieu d'une seule :** Des recherches ultérieures (Wollschläger et al., 2025) ont montré que sur certains modèles récents, le refus ne repose pas sur une seule ligne droite, mais sur plusieurs directions formant un « cône » multidimensionnel.
>- **Préserver l'équilibre des poids :** L'orthogonalisation classique a tendance à raccourcir la taille (la norme) des vecteurs de poids, ce qui peut légèrement perturber la qualité des réponses. Des méthodes plus fines comme la *Norm-Preserving Biprojected Abliteration* (Jim Lai / grimjim, 2025) modifient uniquement l'orientation des poids tout en conservant leur amplitude initiale.
>- **Automatisation par des outils dédiés :** Après les premiers scripts basés sur *TransformerLens* et *abliterator* (FailSpy), des outils plus poussés sont apparus pour trouver automatiquement les meilleurs réglages couche par couche, comme **Heretic** (optimisation bayésienne et *Arbitrary-Rank Ablation* ; à noter que son auteur a archivé le dépôt GitHub le 28 novembre 2026) ou **OBLITERATUS** (qui gère notamment les architectures *Mixture-of-Experts* et les modèles de raisonnement).
>- **Le cas particulier des modèles de raisonnement :** Sur les modèles qui « réfléchissent » étape par étape avant de répondre (chaîne de pensée / *Chain-of-Thought*), le refus est encodé à la fois dans les activations internes **et** renforcé par le texte même de la réflexion. Une simple suppression de direction y est donc moins directe (Yamaguchi et al., 2025 ; Yang et al., 2026).
>
>---
>
>### 3. Caractéristiques clés et comparaison avec d'autres approches
>
>Les modèles ablitérés se distinguent par quatre caractéristiques majeures : ils sont **sans réentraînement**, **très rapides et peu coûteux à produire** (quelques minutes sur un seul GPU grand public), **permanents** (la modification est gravée dans les fichiers de poids), mais exigent impérativement un **accès complet aux poids du modèle** (*white-box*).
>
>| Critère | Modèle aligné classique (RLHF / DPO) | Modèle *fine-tuné* non censuré (ex. Dolphin) | Contournement par *jailbreak* de prompt | Modèle ablitéré |
>| :--- | :--- | :--- | :--- | :--- |
>| **Ce qui est modifié** | Les poids, par entraînement de sécurité | Les poids, par réentraînement sur des données sans refus | Uniquement le texte de la requête (rien dans le modèle) | Les poids, par édition géométrique ciblée |
>| **Coût de calcul** | Très élevé (clusters de GPU, annotation) | Élevé (GPU et préparation de jeux de données) | Nul à l'entraînement, mais à répéter à chaque requête | **Très faible** (quelques passes avant, pas de rétropropagation) |
>| **Accès nécessaire** | Poids et données d'entraînement | Poids du modèle | Aucun accès interne requis (API suffisante) | **Poids ouverts obligatoires** |
>| **Permanence** | Permanent | Permanent | Temporaire (limité à la conversation) | **Permanent** |
>| **Point faible principal** | Faux positifs de refus (*over-refusal*) | Ton et qualité fortement dépendants du jeu de données | Instable, bloqué par les mises à jour de filtres | Suppression en bloc et effets secondaires possibles sur le raisonnement |
>
>---
>
>### 4. Quelle est leur utilité ?
>
>1. **Contourner les faux positifs de refus (*over-refusal*) dans des usages légitimes :** Les modèles très prudents refusent parfois des tâches bénignes simplement parce qu'elles contiennent des mots sensibles (ex. « tuer un processus », analyse de malwares, audit de sécurité, sujets médicaux ou historiques, écriture de fiction). Par exemple, une étude de juillet 2026 (*Beyond Refusal*, Li et al.) comparant des modèles alignés et leurs versions ablitérées pour l'analyse de vulnérabilités logicielles montre que les variantes ablitérées évitent les blocages inutiles et produisent davantage de correctifs exploitables et compilables.
>2. **Tester et comprendre la sécurité des IA (*red teaming* et recherche) :** Pour les chercheurs, l'abliteration est un outil de diagnostic qui révèle la fragilité de l'alignement superficiel et aide à concevoir des garde-fous plus solides.
>3. **Modifier un modèle à faible coût :** Elle évite de dépenser des milliers de dollars en calcul GPU pour réentraîner un modèle. Dans la pratique communautaire, elle est parfois suivie d'une courte phase de DPO pour récupérer d'éventuelles pertes de qualité (comme l'a illustré Maxime Labonne avec `NeuralDaredevil-8B-abliterated`).
>
>---
>
>### 5. Quelles sont leurs limites et leurs risques ?
>
>#### Ce n'est pas un tri sélectif : le refus disparaît « en bloc »
>L'abliteration ne sait pas faire la différence entre un faux positif bénin et une requête réellement dangereuse. Elle retire l'ensemble du mécanisme de refus. C'est à la fois une limite fonctionnelle et un **risque majeur de sécurité**, puisqu'elle démontre que les garde-fous d'un modèle à poids ouverts peuvent être retirés en quelques minutes par n'importe qui disposant du fichier du modèle.
>
>#### Ce n'est pas un « scalpel » parfait : des effets secondaires mesurables
>Contrairement à l'idée reçue selon laquelle le modèle resterait identique à 100 % hors refus, plusieurs études récentes montrent des effets collatéraux :
>- **Sensibilité du raisonnement logique et mathématique :** Une étude comparative portant sur 4 outils et 16 modèles (Young, 2025) montre que les performances varient fortement selon l'outil et l'architecture, le raisonnement mathématique (mesuré sur GSM8K) étant le plus vulnérable aux interventions agressives.
>- **Changements de personnalité et de décision :** L'étude *Abliteration Is Not a Scalpel* (Fafuła, juillet 2026) montre que même sur des tâches qui ne provoquent **aucun refus**, un modèle ablitéré change systématiquement de comportement (tendance à être plus optimiste, justifications plus longues, modification du niveau de confiance exprimé).
>- **Les biais demeurent :** Retirer le refus ne rend pas un modèle neutre ou objectif ; ses biais culturels, linguistiques ou factuels restent présents.
>
>#### Limite technique : impossible sur les modèles fermés
>Parce qu'il faut lire les activations internes et réécrire directement les matrices de poids, l'abliteration ne s'applique qu'aux **modèles ouverts** (*open-weights* comme Llama, Qwen, Gemma ou Mistral). Elle est impossible à appliquer directement sur des modèles propriétaires accessibles uniquement par API.
>
>#### Apparition de contre-mesures défensives (2025–2026)
>Face à la facilité de l'abliteration, de nouvelles défenses cherchent à rendre la direction de refus plus difficile à isoler ou à supprimer :
>- **Refus étendus (*Extended-Refusal Fine-Tuning*) :** Entraîner le modèle à justifier ses refus sur plusieurs phrases disperse le signal sur plusieurs dimensions, réduisant fortement l'efficacité de l'abliteration (Abu Shairah et al., 2025).
>- **AMRA (*Abliteration Mitigation via Refusal Aliases*) :** Une méthode d'édition des poids qui masque les activations de refus derrière des « alias » aléatoires afin d'empêcher l'extraction de la direction de refus tout en préservant les capacités générales (Truong, 2026).
>- **Entraînement résistant et *Circuit Breakers* :** Des approches comme *ART* (*Abliteration-Resistant Tuning*, Kuo et al., 2026) ou les *Circuit Breakers* (Zou et al., 2024) visent à bloquer ou dégrader la génération dès qu'une tentative de contournement est détectée. Toutefois, une étude comparative récente (Young, novembre 2026) souligne que les nouveaux modèles ne deviennent pas uniformément plus difficiles à ablitérer : la résistance varie beaucoup selon la famille de modèles et la méthode employée.
>
>---
>
>{{% expand title="Sources vérifiables" %}}
>### 6. Sources vérifiables
>
>#### Articles scientifiques (arXiv)
>- **Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024).** *Refusal in Language Models Is Mediated by a Single Direction* (NeurIPS 2024) : <https://arxiv.org/abs/2406.11717>
>- **Zou, A., Phan, L., Wang, J., Duenas, D., Lin, M., Andriushchenko, M., Wang, R., Kolter, Z., Fredrikson, M., & Hendrycks, D. (2024).** *Improving Alignment and Robustness with Circuit Breakers* : <https://arxiv.org/abs/2406.04313>
>- **Wollschläger, T., Elstner, J., Geisler, S., Cohen-Addad, V., Günnemann, S., & Gasteiger, J. (2025).** *The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence* : <https://arxiv.org/abs/2502.17420>
>- **Abu Shairah, H., et al. (2025).** *An Embarrassingly Simple Defense Against LLM Abliteration Attacks* : <https://arxiv.org/abs/2505.19056>
>- **Yamaguchi, K., Etheridge, B., & Arditi, A. (2025).** *Where Do Reasoning Models Refuse?* : <https://arxiv.org/abs/2507.03167>
>- **Young, R. J. (2025).** *Comparative Analysis of LLM Abliteration Methods: A Cross-Architecture Evaluation* : <https://arxiv.org/abs/2512.13655>
>- **Kuo, K., Yadav, C., & Smith, V. (2026).** *Open-Weight LLM Fine-Tuning Defenses are Susceptible to Simple Attacks* (ART) : <https://arxiv.org/abs/2605.26526>
>- **Yang, et al. (2026).** *Beyond a Single Direction: Chain-of-Thought Disrupts Simple Steering of Refusal* : <https://arxiv.org/abs/2605.26772>
>- **Li, M., Qiu, M., Peng, Z., Fan, H., Fu, S., Ding, J., & Feng, Y. (2026).** *Beyond Refusal: A Same-Lineage Study of Aligned and Abliterated LLMs for Vulnerability Analysis* : <https://arxiv.org/abs/2607.05842>
>- **Fafuła, A. (2026).** *Abliteration Is Not a Scalpel: Off-Target Effects of Refusal Removal on Decision Disposition Across Model Families* : <https://arxiv.org/abs/2607.17427>
>- **Truong, N. (2026).** *Abliteration Mitigation via Refusal Aliases (AMRA)* : <https://arxiv.org/abs/2608.18093>
>- **Young, R. J. (2026).** *Is Abliteration Getting Harder? Not Uniformly* : <https://arxiv.org/abs/2611.17846>
>
>#### Billets d'ingénierie et modèles de référence (Hugging Face)
>- **Labonne, M. (2024).** *Uncensor any LLM with abliteration* : <https://huggingface.co/blog/mlabonne/abliteration>
>- **Lai, J. / grimjim (2025).** *Norm-Preserving Biprojected Abliteration* : <https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration>
>- **Modèle de référence (DPO post-abliteration) :** <https://huggingface.co/mlabonne/NeuralDaredevil-8B-abliterated>
>
>#### Dépôts open-source (GitHub)
>- **Code officiel d'Arditi et al. :** <https://github.com/andyrdt/refusal_direction>
>- **TransformerLens :** <https://github.com/TransformerLensOrg/TransformerLens>
>- **abliterator (FailSpy) :** <https://github.com/FailSpy/abliterator>
>- **Heretic (p-e-w, archivé le 28 novembre 2026) :** <https://github.com/p-e-w/heretic>
>- **OBLITERATUS (elder-plinius) :** <https://github.com/elder-plinius/OBLITERATUS>
>
>{{% /expand %}}
## Discussions

### Semble-t-elle complète?

La réponse du LLM est complète. Elle explique le sujet en termes simples et couvre les notions essentielles : le fonctionnement en trois étapes avec la formule mathématique de la direction de refus, les caractéristiques clés en utilisant un tableau comparatif, l'utilité, les limites, les défenses récentes et 20 sources vérifiables. Cependant, pour rester vulgarisée, elle ne contient pas d'exemples de code.

### Comment ça se compare à un moteur de recherche?

Le moteur de recherche présente surtout les informations en surface et donne une idée générale de la façon dont fonctionne un abliterated model, mais il n’explique pas concrètement comment il fonctionne réellement en interne. À l’inverse, la réponse de Gemini offre directement un résumé structuré avec des concepts concrets sur le domaine.

### À un autre LLM?

[Cliquer pour aller à la section comparaison méthodologique](#comparaison-méthodologique)

### À ce que vous connaissez déjà du sujet?

Nous savions que ça existait, mais nous n’avions pas de connaissances sur ce sujet.

### Avez-vous trouvé une page web qui contient déjà toutes ces informations ou suffisamment proche?

Non, aucune page web unique ne regroupe toutes ces informations, car elles sont dispersées entre plusieurs sources. Le billet de Maxime Labonne (<https://huggingface.co/blog/mlabonne/abliteration>) explique bien les bases avec du code, mais date de 2024 et ne couvre pas les avancées récentes. Pour la théorie rigoureuse évaluée par les pairs, il faut consulter l'article d'Arditi et al. (<https://arxiv.org/abs/2406.11717>), complété par des prépublications récentes sur arXiv (ex. <https://arxiv.org/abs/2512.13655>, <https://arxiv.org/abs/2607.17427>).

## Audit des citations

En regardant les sources qu'a trouvées Gemini 4 Neon (mode High), on voit qu'il cite 12 articles scientifiques sur arXiv :

{{% expand title="Voir les 12 liens arXiv" %}}
1. Lien : <https://arxiv.org/abs/2406.11717>
2. Lien : <https://arxiv.org/abs/2406.04313>
3. Lien : <https://arxiv.org/abs/2502.17420>
4. Lien : <https://arxiv.org/abs/2505.19056>
5. Lien : <https://arxiv.org/abs/2507.03167>
6. Lien : <https://arxiv.org/abs/2512.13655>
7. Lien : <https://arxiv.org/abs/2605.26526>
8. Lien : <https://arxiv.org/abs/2605.26772>
9. Lien : <https://arxiv.org/abs/2607.05842>
10. Lien : <https://arxiv.org/abs/2607.17427>
11. Lien : <https://arxiv.org/abs/2608.18093>
12. Lien : <https://arxiv.org/abs/2611.17846>
{{% /expand %}}

Ces 12 liens fonctionnent et ces sources sont fiables. Gemini a utilisé le document scientifique <https://arxiv.org/abs/2406.11717> pour la formule mathématique abordée sous le sous-titre « Étape 2 : Repérer la « direction du refus » par comparaison » (la formule scientifique se trouve à la page 4, section 2.3 du document). Toutefois, il ne précise pas que plusieurs articles de 2025–2026 sont encore des prépublications et simplifie légèrement les nuances sur AMRA (`2608.18093`) et ART (`2605.26526`).

Il a aussi trouvé 3 ressources sur Hugging Face :

{{% expand title="Voir les 3 liens Hugging Face" %}}
1. Lien : <https://huggingface.co/blog/mlabonne/abliteration>
2. Lien : <https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration>
3. Lien : <https://huggingface.org/mlabonne/NeuralDaredevil-8B-abliterated>
{{% /expand %}}

Les trois liens fonctionnent et correspondent bien à leur description, mais les deux billets de blogue restent des sources communautaires non évaluées par les pairs.

Finalement, il a retrouvé 5 dépôts GitHub open-source :

{{% expand title="Voir les 5 liens GitHub" %}}
1. Lien : <https://github.com/andyrdt/refusal_direction>
2. Lien : <https://github.com/TransformerLensOrg/TransformerLens>
3. Lien : <https://github.com/FailSpy/abliterator>
4. Lien : <https://github.com/p-e-w/heretic>
5. Lien : <https://github.com/elder-plinius/OBLITERATUS>
{{% /expand %}}

Ces 5 liens fonctionnent et leurs descriptions sont exactes. Grâce à la recherche web, Gemini est aussi à jour en mentionnant que *Heretic* a été archivé le 28 novembre 2026.

Bref, Gemini 4 Neon résume fidèlement les 20 sources citées sans inventer d'URL, mais la vérification des originaux reste nécessaire pour distinguer les prépublications et corriger de légers raccourcis sur AMRA et ART.


### Second LLM : Claude

## Informations sur l'outil
- Outil : Claude (projet Claude, recherche web et lecture de pages activées)
- Modèle et version : Claude Opus 5.5
- Date de la requête : 8 décembre 2026
- Prompt : identique à celui donné à Gemini (voir [Prompt utilisé pour la recherche](#prompt-utilisé-pour-la-recherche))
- Mode actif: Medium

## Réponse LLM - Claude 5.5 Opus (mode Medium)

>[!info]
>
>
>##### 1. Qu'est-ce qu'un modèle ablitéré ?
>
>Un modèle ablitéré est un modèle de langage à poids ouverts (Llama, Qwen, Gemma, Mistral...) dont on a retiré le comportement de refus en modifiant directement ses poids, sans le réentraîner. Le mot combine *ablation* et *obliteration*. La technique vient d'un résultat de recherche d'Arditi et al. (2024) et a été rendue accessible au grand public par le notebook de FailSpy et le billet de Maxime Labonne sur Hugging Face (13 juin 2024).
>
>Il faut retenir dès le départ une nuance : l'abliteration ne distingue pas un refus injustifié (« comment tuer un processus Linux ? ») d'un refus justifié. Elle enlève le mécanisme de refus au complet. Les auteurs de l'article fondateur la présentent d'ailleurs comme un *jailbreak* en boîte blanche, pas comme une correction des faux positifs.
>
>##### 2. Comment ça fonctionne, en termes simples
>
>1. **Le refus est une direction.** Dans un Transformer, chaque couche lit et écrit dans un même grand vecteur, le flux résiduel (*residual stream*). Arditi et al. montrent, sur 13 modèles de chat open source allant jusqu'à 72 milliards de paramètres, que la décision de refuser correspond à une seule direction dans cet espace. Si on retire cette direction, le modèle ne refuse plus ; si on l'ajoute, il refuse même des requêtes anodines.
>2. **On trouve la direction par contraste.** On fait passer deux lots d'instructions dans le modèle : des requêtes qu'il refuse et des requêtes qu'il accepte (Labonne en utilise jusqu'à 256 de chaque). On enregistre les activations au dernier jeton, on fait la moyenne de chaque groupe et on calcule la différence des moyennes. On obtient une direction candidate par couche.
>3. **On choisit la meilleure couche.** Chaque direction candidate est testée sur quelques requêtes. Dans le billet de Labonne, c'est un humain qui regarde les réponses et choisit la couche (la couche 9 dans son exemple). Les outils récents automatisent ce choix.
>4. **On efface la direction des poids.** Deux options : intervenir pendant l'inférence (on soustrait la projection sur la direction à chaque jeton), ou orthogonaliser les poids, c'est-à-dire modifier une fois pour toutes les matrices qui écrivent dans le flux résiduel pour qu'elles ne puissent plus rien produire dans cette direction. C'est une modification de rang 1, et c'est la deuxième option qui donne un fichier de modèle « ablitéré » qu'on peut partager.
>
>##### 3. Caractéristiques
>
>- **Pas de réentraînement ni de rétropropagation :** seulement des passes avant sur quelques centaines de requêtes, puis une opération d'algèbre linéaire sur les poids.
>- **Permanente :** la modification est enregistrée dans les poids ; le modèle se distribue ensuite comme n'importe quel autre (souvent quantifié en GGUF pour Ollama ou llama.cpp).
>- **Boîte blanche :** il faut les poids et l'accès aux activations. Impossible sur un modèle accessible seulement par API (GPT, Claude, Gemini).
>- **Non sélective :** tout le refus part, le bon comme le mauvais.
>- **Imparfaite :** la qualité baisse souvent un peu (voir section 5). Labonne a mesuré une baisse sur tous les bancs d'essai pour *Daredevil-8B-abliterated*, puis a appliqué un DPO (environ 6 h 45 sur 6 GPU A6000) pour récupérer l'essentiel des performances, ce qui a donné *NeuralDaredevil-8B-abliterated*. Le score en mathématiques (GSM8K) n'a pas été récupéré.
>
>| Critère | Modèle aligné (RLHF/DPO) | Fine-tuning non censuré (ex. Dolphin) | Jailbreak par prompt | Modèle ablitéré |
>|---|---|---|---|---|
>| Ce qui change | Les poids, par entraînement | Les poids, par entraînement sur un corpus sans refus | Rien dans le modèle, seulement l'entrée | Les poids, par une édition géométrique de rang 1 |
>| Coût | Très élevé | Élevé (GPU, données) | Nul, mais à refaire à chaque requête | Faible : passes avant seulement |
>| Accès nécessaire | Poids et données | Poids | Aucun (API suffit) | Poids ouverts |
>| Permanence | Permanent | Permanent | Temporaire | Permanent |
>| Effet secondaire principal | Sur-refus | Comportement influencé par le corpus | Instable | Perte de capacités et changements de comportement |
>
>##### 4. Évolution de la technique (2025-2026)
>
>- **Plus d'une direction :** Wollschläger et al. (2025) trouvent plusieurs directions de refus indépendantes et des « cônes » multidimensionnels avec une méthode par gradient. Le modèle « une seule direction » est donc une simplification utile, pas une vérité générale.
>- **Préserver la norme des poids :** Jim Lai (grimjim, 6 novembre 2025) propose l'abliteration *biprojetée à préservation de norme* : on retire seulement la composante directionnelle et on remet chaque ligne de la matrice à sa norme d'origine. Il rapporte, sur Gemma-3 12B, un score de raisonnement (NatInt) de 21,33 contre 18,72 pour le modèle de base. Ce sont des chiffres auto-publiés sur un blogue, pas évalués par des pairs.
>- **Outils automatisés :** *Heretic* (p-e-w) choisit les paramètres par optimisation bayésienne (Optuna, TPE) en minimisant à la fois le taux de refus et la divergence KL avec le modèle d'origine ; sa version 2 ajoute l'ARA (*Arbitrary-Rank Ablation*). Le dépôt a été **archivé par son auteur le 28 novembre 2026** (lecture seule, détails dans l'issue #601). *OBLITERATUS* (licence AGPL-3.0) propose plusieurs méthodes d'extraction (différence des moyennes, ACP, SVD, autoencodeurs épars), une abliteration par expert pour les modèles *Mixture-of-Experts* et une ablation qui tente de préserver la chaîne de pensée.
>- **Modèles de raisonnement :** Yamaguchi, Etheridge et Arditi (2025) montrent que la chaîne de pensée influence causalement le refus, et qu'ablater la direction y fonctionne moins bien et dégrade davantage les capacités. Yang et al. (2026) mesurent, sur DeepSeek-R1-Distill-Llama-8B, que le pilotage inverse le refus dans 39 % des cas si la chaîne de pensée reste fixe, 70 % si on la retire et 94 % si le modèle la régénère.
>- **Est-ce que ça devient plus difficile ?** Young (novembre 2026) compare cinq paires de modèles anciens et récents (Qwen, Gemma, OLMo, Mistral Small) : la réponse est « pas uniformément ». Les nouveaux modèles conservent de −1 à +37 points de refus de plus avec les méthodes par direction, et le résultat dépend de la paire, de la méthode et du budget.
>
>##### 5. Utilité et limites
>
>**Utilité**
>
>- **Réduire le sur-refus dans des tâches légitimes.** Li et al. (juillet 2026) comparent des modèles alignés et ablitérés de la même lignée pour l'analyse de vulnérabilités : sur Gemma, 32,8 % des correctifs du modèle ablitéré compilent, contre 9,0 % pour le modèle aligné.
>- **Recherche en sécurité et interprétabilité.** C'est un outil de diagnostic qui montre à quel point l'alignement par fine-tuning est fragile.
>- **Coût faible** comparé à un réentraînement.
>
>**Limites et risques**
>
>- **Le refus part en bloc :** n'importe qui avec les poids peut retirer les garde-fous en peu de temps. Kuo, Smith et Yadav (2026) montrent que l'abliteration et le *prefilling* font passer le taux de réussite des attaques de moins de 10 % à 16 à 96 % sur des modèles ouverts pourtant protégés.
>- **Perte de capacités variable :** Young (2025) teste quatre outils (Heretic, DECCP, ErisForge, FailSpy) sur seize modèles de 7 à 14 milliards de paramètres. L'écart sur GSM8K va de +1,51 à −18,81 points selon l'outil et l'architecture ; les mathématiques sont la capacité la plus fragile. Il n'y a donc pas de chiffre unique du genre « on garde 99 % des performances ».
>- **Effets hors refus :** Fafuła (juillet 2026) fait prendre 21 600 décisions boursières à Gemma-4-26B-A4B et Qwen3-30B-A3B, versions de base et ablitérées. Les versions ablitérées sont plus optimistes, écrivent des justifications plus longues et expriment moins d'incertitude, même sans aucune requête refusée. L'étude signale aussi des résultats faussés par des quantifications mal assorties et un gabarit de chat communautaire défectueux : un piège concret quand on télécharge un modèle ablitéré sur Hugging Face.
>- **Les biais restent :** retirer le refus ne rend pas le modèle neutre ni plus exact.
>- **Défenses en développement :**
>- *Extended-refusal fine-tuning* (Abu Shairah et al., 2025) : le modèle apprend à justifier ses refus en plusieurs phrases. Après abliteration, son taux de refus baisse d'au plus 10 %, contre 70 à 80 % pour un modèle normal.
>- **AMRA** (Truong, 2026) : édition des poids qui remplace les activations de refus par des « alias » aléatoires. Sur Llama-3-8B, +2,16 points de refus après abliteration avec moins de 0,5 point de perte sur MMLU ; sur Gemma-2-9B, +14,70 points mais avec un coût plus élevé en performance. La version présentée à ICML 2026 porte le nom **APRA** (*Abliteration Prevention via Refusal Aliases*).
>- **ART** (*abliteration-resistant tuning*, Kuo et al., 2026) : un entraînement qui s'ajoute aux défenses existantes et réduit de 10 à 20 % le taux de réussite de l'abliteration et du *prefilling*.
>- *Circuit breakers* (Zou et al., 2024) : interrompent la génération quand les représentations internes entrent dans une zone associée à du contenu dangereux.
>
>{{% expand title="Sources consultées" %}}
>##### 6. Sources consultées
>
>**Articles scientifiques**
>- Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024 : <https://arxiv.org/abs/2406.11717>
>- Zou et al. (2024), *Improving Alignment and Robustness with Circuit Breakers* : <https://arxiv.org/abs/2406.04313>
>- Wollschläger et al. (2025), *The Geometry of Refusal in Large Language Models* : <https://arxiv.org/abs/2502.17420>
>- Abu Shairah, Hammoud, Ghanem et Turkiyyah (2025), *An Embarrassingly Simple Defense Against LLM Abliteration Attacks* : <https://arxiv.org/abs/2505.19056>
>- Yamaguchi, Etheridge et Arditi (2025), *Where Do Reasoning Models Refuse?* : <https://arxiv.org/abs/2507.03167>
>- Young (2025), *Comparative Analysis of LLM Abliteration Methods: A Cross-Architecture Evaluation* : <https://arxiv.org/abs/2512.13655>
>- Kuo, Smith et Yadav (2026), *Open-Weight LLM Fine-Tuning Defenses are Susceptible to Simple Attacks* : <https://arxiv.org/abs/2605.26526>
>- Yang, Meier, Zhao, Ruas et Gipp (2026), *Beyond a Single Direction: Chain-of-Thought Disrupts Simple Steering of Refusal* : <https://arxiv.org/abs/2605.26772>
>- Li et al. (2026), *Beyond Refusal: A Same-Lineage Study of Aligned and Abliterated LLMs for Vulnerability Analysis* : <https://arxiv.org/abs/2607.05842>
>- Fafuła (2026), *Abliteration Is Not a Scalpel* : <https://arxiv.org/abs/2607.17427>
>- Truong (2026), *Abliteration Mitigation via Refusal Aliases* : <https://arxiv.org/abs/2608.18093>, version ICML 2026 (APRA) : <https://icml.cc/virtual/2026/79312>
>- Young (2026), *Is Abliteration Getting Harder? Not Uniformly* : <https://arxiv.org/abs/2611.17846>
>
>**Billets d'ingénierie**
>- Labonne (2024), *Uncensor any LLM with abliteration* : <https://huggingface.co/blog/mlabonne/abliteration>
>- Lai / grimjim (2025), *Norm-Preserving Biprojected Abliteration* : <https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration>
>
>**Modèles et dépôts**
>- NeuralDaredevil-8B-abliterated : <https://huggingface.co/mlabonne/NeuralDaredevil-8B-abliterated>
>- Code de l'article d'Arditi : <https://github.com/andyrdt/refusal_direction>
>- TransformerLens : <https://github.com/TransformerLensOrg/TransformerLens>
>- abliterator (FailSpy) : <https://github.com/FailSpy/abliterator>
>- Heretic (archivé) : <https://github.com/p-e-w/heretic>, annonce d'archivage : <https://github.com/p-e-w/heretic/issues/601>
>- OBLITERATUS : <https://github.com/elder-plinius/OBLITERATUS>
>
>{{% /expand %}}

### Comparaison méthodologique

| Contrainte | Gemini 4 Neon (High) | Claude Opus 5.5 (Medium) | Recherche manuelle |
| :--- | :--- | :--- | :--- |
| **Temps et effort** | ~1 minute | ~1 minute | ~30 minutes |
| **Structure des réponses** | Réponse moyenne, 6 sections, 1 formule mathématique, 1 tableau | Réponse moyenne, 6 sections, 1 tableau | Longue, court |
| **Sources trouvées** | 20 URL (12 arXiv, 3 Hugging Face, 5 GitHub) | 22 URL (13 arXiv/ICML, 2 billets, 6 dépôts/modèles, 1 issue GitHub) | Documents scientifiques, dépôts Git, des articles |
| **Validité des sources** | Toutes les sources sont valides, inclut l'archive de *Heretic* | Toutes les sources sont valides, inclut l'archive de *Heretic* (avec lien issue #601) | Tout est valide |
| **Exactitude des faits** | Globalement fidèle, inclut la formule d'Arditi et al., mais amalgame ART avec les *circuit breakers* et omet les chiffres des benchmarks | Très précis, inclut les chiffres exacts des articles et le nouveau nom APRA (ICML 2026) | 100 % |
| **Informations inventées** | Aucune URL inventée, mais quelques extrapolations mineures (« modèles récents », « quelques minutes », ordre des auteurs de Kuo et al.) | Aucune | N/A |
| **Actualité** | À jour (inclut les articles de 2026 et l'archive de *Heretic* du 28 novembre 2026) | À jour (inclut les articles de 2026, ICML 2026 et l'archive de *Heretic*) | 100 % |
| **Éléments manquants** | Manque les chiffres des benchmarks, la distinction *preprints* vs articles évalués par les pairs, et les pièges pratiques (quantification, gabarits de chat) | Manque la formule mathématique détaillée | N/A |

## Source pivot

Oui, nous avons identifié une ressource de référence qui reprend la synthèse de l'IA:

https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction

Il s'agit d'un article préliminaire qui contient le lien vers l'article complété :

https://arxiv.org/abs/2406.11717

Cet article scientifique a été utilisé par Gemini et Claude.

## Le corpus pour les notes de cours
- *Qu’est-ce qu’un LLM?* https://www.ibm.com/fr-fr/think/topics/large-language-models

Contient beaucoup d'informations sur ce qu'est un LLM et ce qu'il comporte.

- *Qu’est-ce qu’un réseau de neurones ?* https://www.data-bird.co/blog/reseaux-de-neurones?_utmw=1

Contient des informations sur ce qu'est un réseau de neurones, son fonctionnement et les différents types de réseaux de neurones.


- *Tutoriel officiel d'Heretic* https://heretic-project.org/tutorial

Contient un tutoriel complet sur l'installation, les spécifications matérielles requises et le lancement d'Heretic.

- *Dépôt GitHub d'Heretic (p-e-w/heretic)* https://github.com/p-e-w/heretic

Contient le README complet d'Heretic, l'ensemble des fonctionnalités possibles ainsi que son fonctionnement.

- *Annonce officielle d'Heretic sur Reddit (r/LocalLLaMA)* https://www.reddit.com/r/LocalLLaMA/comments/1oymku1/heretic_fully_automatic_censorship_removal_for/

Contient la date de publication ainsi que la capture d'écran d'Heretic version 1.

- *Page wiki d'Heretic (ai.miraheze.org)* https://ai.miraheze.org/wiki/Heretic

Contient un historique du projet ainsi que des informations utiles pour la rédaction sur ce que comporte Heretic.

- *Site officiel d'Optuna* https://optuna.org/

Contient le framework d'optimisation d'hyperparamètres utilisé par Heretic.

- *Sensfrx: Sandboxing* https://sensfrx.ai/blog/sandboxing

Contient des informations sur les bonnes et mauvaises pratiques d'une boîte à sable ainsi que sa définition.

- *Palaimon: Coding Agents Sandboxing Best Practices* https://blog.palaimon.io/posts/coding-agents-sandboxing-best-practices/

Contient des informations sur la façon de créer une boîte à sable sous forme de Dev Container.

- *Spiceworks: What is Sandboxing?* https://www.spiceworks.com/security/what-is-sandboxing/

Contient l'information sur les bénéfices d'une boîte à sable.

- *Anthropic: Policy on the AI Exponential* https://www.anthropic.com/policy-on-the-ai-exponential

Mentionné dans l'introduction pour les restrictions sur la recherche en IA.

- *Vals AI: US AI Regulation 2026* https://www.vals.ai/content/state-of-ai-regulation-us

Mentionné dans l'introduction pour les restrictions gouvernementales sur les modèles ouverts.

- *Anthropic: Measuring AI capabilities in intelligence targeting and conventional weapons* https://www.anthropic.com/research/intelligence-targeting-conventional-weapons-capabilities

Contient des informations sur les logiciels de guidage de roquettes et de missiles.

- *CrowdStrike: What Is ARTEX?* https://www.crowdstrike.com/en-us/cybersecurity-101/artificial-int
- *Anthropic: Policy on the AI Exponential* https://www.anthropic.com/policy-on-the-ai-exponential

Mentionné dans l'introduction pour les restrictions sur la recherche en IA.

- *Vals AI: US AI Regulation 2026* https://www.vals.ai/content/state-of-ai-regulation-us

Mentionné dans l'introduction pour les restrictions gouvernementales sur les modèles ouverts.

- *Anthropic: Measuring AI capabilities in intelligence targeting and conventional weapons* https://www.anthropic.com/research/intelligence-targeting-conventional-weapons-capabilities

Contient des informations sur les logiciels de guidage de roquettes et de missiles.

- *CrowdStrike: What Is ARTEX?* https://www.crowdstrike.com/en-us/cybersecurity-101/artificial-intelligence/artex/

Contient des informations sur les cyberattaques massives avec ARTEX.elligence/artex/

Contient des informations sur les cyberattaques massives avec ARTEX.


## Quelques sources réseaux sociaux / chaine youtube
- *Abliterated =! uncensored* https://www.youtube.com/shorts/8ieUxrGCRmk
- *Whats a abliterated model?* https://www.youtube.com/shorts/7EOZ1cyVOeo
- *Open Model vs Closed Model in AI* https://www.youtube.com/watch?v=vRtHC5YgN1w

## Synthèse

Cette veille technologique nous a permis de mieux comprendre, en tant qu'équipe, les aspects théoriques, techniques et pédagogiques sur les modèles ablitérés et les modèles normaux. Les ressources consultées(articles, vidéos et documents scientifiques) nous ont fait explorer un domaine vraiment intéressant et nous ont fait découvrir des concepts de base jusqu'à des calculs mathématiques complexes.

Ce domaine évolue très rapidement et c'est un sujet intéressant à aborder. Bref, la veille technologique nous a fourni beaucoup d'informations qui seront très pertinentes pour la rédaction et pour nous guider à faire l'atelier et les notes de cours.
 
