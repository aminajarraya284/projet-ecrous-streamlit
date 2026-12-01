# Contrôle qualité des écrous métalliques (Streamlit)

Application de démonstration du projet de computer vision « Détection d'anomalies sur écrous » (MVTec AD, catégorie `metal_nut`).
Elle analyse une photo d'écrou, la déclare **normale** ou **défectueuse** par comparaison d'un score d'anomalie à un seuil, et affiche une carte de chaleur des zones suspectes.

Deux modèles, entraînés uniquement sur des écrous normaux (exécution v2.2 du 01/12/2026) :

| Modèle | AUROC image | AUROC pixel | Rappel | Spécificité | Latence (CPU) |
|---|---|---|---|---|---|
| **PatchCore** (WideResNet-50-2 ImageNet, coreset 10 %) | 0,993 | 0,988 | 0,989 | 0,818 | ≈ 200 ms |
| Autoencodeur convolutif (MSE) | 0,416 | 0,778 | 0,022 | 0,955 | ≈ 15 ms |

Seuil : quantile 95 % des scores de 22 écrous normaux de calibration. Mesures sur les 115 images du test officiel (93 défectueuses).
L'autoencodeur est gardé pour comparaison : il manque la plupart des défauts.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

Sur https://share.streamlit.io : « Create app » → « Deploy a public app from GitHub » → dépôt `projet-ecrous-streamlit`, branche `main`, fichier principal `app.py`.
Au premier chargement de PatchCore, les poids ImageNet officiels (≈ 130 Mo) sont téléchargés puis vérifiés par empreinte SHA-256.

## Contenu

- `app.py` : interface Streamlit ; `src/` : modèles et inférence ; `configs/defaut.json` : réglages.
- `modeles/` : poids des autoencodeurs, banque mémoire de PatchCore, `seuils.json`.
- `exemples/` : 10 images du dataset (normales et 4 types de défauts).

## Licence des données

Les images d'exemple proviennent de MVTec AD (P. Bergmann et al., CVPR 2019), sous licence CC BY-NC-SA 4.0 : usage non commercial uniquement.
https://www.mvtec.com/company/research/datasets/mvtec-ad
