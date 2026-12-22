# CNN entraîné de zéro et transfert d'apprentissage sur Animals-10

Master IA, cohorte de mars. Auteur : **Diouf François Pape**  
Vidéo de présentation : [lien](https://drive.google.com/file/d/164RUhcB9oElzFMFhBFqH9AVecEyQiqD1/view?usp=sharing)

## Objectif

Comparer un CNN entraîné de zéro et un ResNet-18 préentraîné sur les dix classes d'Animals-10 :
convergence, performances par classe et coût d'entraînement.

## Environnement

1. Python 3.10 ou plus récent, dans un environnement virtuel.
2. Installer `torch` et `torchvision` avec la commande donnée par le
   [sélecteur officiel](https://pytorch.org/get-started/locally/) pour votre GPU. Sous Windows,
   un simple `pip install torch` peut installer une version sans GPU.
3. Installer le reste : `pip install -r requirements.txt`

Vérifier le GPU :

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Les versions exactes et le matériel utilisés pour les résultats sont enregistrés dans
`results/environment.json`.

## Données

- Source : [Animals-10, Alessio Corrado, Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
- Version : 2 (614,35 Mo, 26 179 images), licence GPL 2 selon la page Kaggle
- Date téléchargement: 19 Décembre 2026
- Téléchargement : archive Kaggle à décompresser, ou `kagglehub` (option B du notebook)
- Organisation attendue : `data/animals10/raw-img/<classe>/*`, avec dix dossiers aux noms italiens

Le chemin se règle avec `DATA_ROOT`, dans la section 1 du notebook. Les données ne sont pas dans le dépôt.

## Protocole

- Contrôle séparé des fichiers illisibles et des doublons exacts : aucun trouvé. Les 26 179 images sont conservées,
  sans exclusion.
- Partitions stratifiées 70 / 15 / 15, graine 42, enregistrées dans `artifacts/split.csv`.
- Images 224 x 224, normalisation ImageNet. Augmentation sur le train uniquement : recadrage
  aléatoire, retournement horizontal, légère variation de couleur.
- Budget commun : 30 époques au maximum, batch de 32, arrêt anticipé après 4 époques sans progrès du
  F1 macro de validation, `ReduceLROnPlateau` sur la loss de validation, weight decay de 1e-4.
- Learning rate : LR finder, 100 lots d'entraînement par configuration, avec l'optimiseur réel.
  Valeur retenue : minimum de la courbe divisé par 10 (`results/lr_finder.png`, `results/lr_finder.csv`).

| Expérience | Modèle | Optimiseur |
|---|---|---|
| A1 | CNN de zéro, 5 blocs convolutifs | SGD, momentum 0,9 |
| A2 | CNN de zéro, 5 blocs convolutifs | Adam |
| B1 | ResNet-18, `layer4` et tête entraînées | SGD, momentum 0,9 |
| B2 | ResNet-18, `layer4` et tête entraînées | Adam |

**Métriques :** TorchMetrics, sur toutes les prédictions de l'époque. Précision, rappel et F1 sont des
moyennes macro sur les dix classes ; une division par zéro compte pour 0.

**Sélection :** le checkpoint de chaque expérience est celui du meilleur F1 macro de validation.
On retient ensuite une configuration par famille, toujours sur la validation, puis on évalue ces deux
modèles sur le test.

## Journal des versions

| Version | Recherche du LR | Époques max. | A1 | A2 | B1 | B2 | Dossier |
|---|---|---:|---:|---:|---:|---:|---|
| Essai 1 | Grille de trois valeurs | 15 | 0,714 | 0,793 | 0,974 | 0,974 | `essais/1_grille_15_epoques/` |
| Essai 2 | LR finder du cours | 15 | 0,673 | 0,778 | 0,974 | 0,967 | `essais/2_lr_finder_15_epoques/` |
| **Finale** | LR finder du cours | 30 | 0,708 | 0,796 | 0,974 | 0,967 | `results/` |

Les scores sont les F1 macro de **validation**.

- **Essai 1 vers essai 2 :** la recherche du learning rate en adoptant lr_finder.py.
- **Essai 2 vers version finale :** à 15 époques, A2 faisait son meilleur score de validation à la dernière époque et A1 à
  l'avant-dernière. Le maximum passe à 30 pour les quatre expériences ; les autres réglages sont identiques.
- **Test :** il a été évalué à la fin de chaque version. Les changements sont motivés par la méthode du cours et par la
  validation, mais ces évaluations répétées sont une limite.

## Lancer les expériences

1. Ouvrir `notebook.ipynb` depuis ce dossier et régler `DATA_ROOT`.
2. Vérification rapide : mettre `DEBUG = True` (section 6.1) et tout exécuter.
3. Entraînement complet : remettre `DEBUG = False`, redémarrer le noyau et tout exécuter.

Les quatre expériences s'enchaînent dans la section 6.5. Avec `FORCE_RETRAIN = True`, tout est
recalculé. Après une interruption, mettre `FORCE_RETRAIN = False` et relancer le notebook : les
expériences terminées avec la même configuration sont rechargées.

En cas de problème : `NUM_WORKERS = 0` si le DataLoader échoue ; `BATCH_SIZE = 16` (section 3) si la
mémoire du GPU est insuffisante.

## Recharger et évaluer un modèle

Les checkpoints sont écrits dans `checkpoints/` et ne sont pas publiés ; l'étape précédente les
régénère. Chacun contient les poids, la configuration, l'époque, le score de validation,
`class_to_idx` et le prétraitement. La section 6.7 recharge les deux modèles retenus et les évalue.

```python
ckpt = torch.load('checkpoints/B1.pt', map_location=device, weights_only=True)
model = build_model(ckpt['config']['famille'], pretrained=False).to(device)
model.load_state_dict(ckpt['state_dict'])
```

## Résultats et analyse

Matériel : NVIDIA GeForce RTX 3060 Laptop GPU, PyTorch 2.14.1, Torchvision 0.29.1, Python 3.12.

### Quatre expériences (validation)

| Exp. | Modèle | Optimiseur | LR | Paramètres entraînables | Meilleure époque / effectuées | F1 macro val | Durée (min) |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | CNN de zéro | SGD | 0,003 | 981 802 | 26 / 30 | 0,7082 | 20,5 |
| A2 | CNN de zéro | Adam | 0,001 | 981 802 | 20 / 24 | 0,7963 | 16,9 |
| B1 | Transfert ResNet-18 | SGD | 0,02 | 8 527 626 | 12 / 16 | 0,9744 | 8,5 |
| B2 | Transfert ResNet-18 | Adam | 0,003 | 8 527 626 | 7 / 11 | 0,9670 | 5,9 |

### Test final (3 927 images, un modèle retenu par famille)

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| A2 (CNN de zéro, Adam) | 0,583 | 0,804 | 0,811 | 0,771 | 0,788 |
| B1 (Transfert ResNet-18, SGD) | 0,141 | 0,973 | 0,971 | 0,970 | 0,970 |

![LR finder](results/lr_finder.png)

![Validation des quatre expériences](results/comparaison_validation.png)

![Matrices de confusion](results/matrices_confusion.png)

### Analyse

- **Convergence.** Le transfert atteint environ 0,94 de F1 macro de validation dès la première époque. Le CNN de
  zéro part d'environ 0,31. Le transfert montre un surapprentissage modéré, sans baisse du F1.
- **Optimiseur.** Adam est nettement meilleur que SGD pour le CNN de zéro (0,796 contre 0,708). Pour le transfert,
  SGD devance légèrement Adam (0,974 contre 0,967), mais cet écart dépend du learning rate et n'est pas concluant.
- **Classes difficiles.** Pour A2 : vache (F1 de 0,680), chat et mouton. Pour B1 : vache (0,940), mouton et cheval.
- **Erreurs.** A2 classe surtout à tort des chats (52) et des vaches (44) en « Chien ». Parmi les six erreurs les plus confiantes de B1,
  cinq images sont mal étiquetées et une est hors des dix classes.
- **Coût.** B1 fait 7,3 fois moins d'erreurs que A2 et s'entraîne plus vite (8,5 contre 16,9 minutes), mais avec un
  modèle plus gros et des poids appris sur ImageNet.

L'analyse complète et les erreurs commentées sont dans les sections 6.7 à 6.9 du notebook.

## Limites et pistes d'amélioration

- Une seule graine : les petits écarts ne sont pas concluants.
- Deux essais précédents avaient déjà été évalués sur le même test, qui n'est donc plus totalement vierge.
- Le plateau du CNN de zéro peut venir du scheduler, qui réduit vite le learning rate.
- ImageNet contient déjà beaucoup d'animaux, ce qui favorise le transfert.
- Le corpus contient volontairement des étiquettes fausses, annoncées dans sa description. Une
  [réannotation indépendante](https://rapidata.ai/blog/animal-classification) en a compté 483, soit
  environ 2 %. Elles sont conservées telles quelles.
- Le LR finder n'observe que 100 lots, avec une seule graine.
- Le corpus contient des quasi-doublons, non recherchés, qui peuvent se trouver dans des partitions différentes.
- Pistes : plusieurs graines, scheduler moins agressif, loss pondérée par classe, dégel de `layer3`.
