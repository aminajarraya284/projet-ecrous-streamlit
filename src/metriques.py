"""Métriques d'évaluation : AUROC image et pixel, PRO, seuil de décision, classification."""
import numpy as np
from scipy import ndimage
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

_trapeze = getattr(np, "trapezoid", None) or np.trapz


def auroc_image(labels, scores):
    """Capacité à séparer écrous normaux et défectueux (1 = parfait, 0,5 = hasard)."""
    return float(roc_auc_score(labels, scores))


def auroc_pixel(masques, cartes):
    """Capacité à localiser les pixels défectueux."""
    return float(roc_auc_score(masques.ravel().astype(np.uint8), cartes.ravel()))


def auroc_par_defaut(labels, scores, types):
    """AUROC image de chaque type de défaut contre les écrous normaux."""
    labels, scores, types = np.asarray(labels), np.asarray(scores), np.asarray(types)
    resultat = {}
    for t in sorted(set(types) - {"good"}):
        selection = (types == t) | (types == "good")
        resultat[t] = auroc_image(labels[selection], scores[selection])
    return resultat


def score_pro(masques, cartes, fpr_max=0.3, n_points=200):
    """Per-Region Overlap (Bergmann et al.) : chaque défaut compte autant, quelle que soit sa taille.

    Aire sous la courbe PRO en fonction du taux de faux positifs, de 0 à fpr_max, normalisée.
    """
    masques = masques.astype(bool)
    normaux = np.sort(cartes[~masques].ravel())
    regions = []
    for m, c in zip(masques, cartes):
        if m.any():
            etiquettes, n = ndimage.label(m)
            for k in range(1, n + 1):
                regions.append(np.sort(c[etiquettes == k]))
    if not regions:
        return float("nan")

    fprs_cibles = np.linspace(0, fpr_max, n_points)
    indices = np.clip(np.round((1 - fprs_cibles) * (len(normaux) - 1)).astype(int), 0, len(normaux) - 1)
    seuils = normaux[indices]
    fprs = (len(normaux) - np.searchsorted(normaux, seuils, side="right")) / len(normaux)
    pros = np.array([np.mean([1 - np.searchsorted(r, s, side="right") / len(r) for r in regions])
                     for s in seuils])
    ordre = np.argsort(fprs)
    fprs, pros = fprs[ordre], pros[ordre]
    garder = fprs <= fpr_max
    fprs, pros = np.append(fprs[garder], fpr_max), np.append(pros[garder], pros[garder][-1])
    return float(_trapeze(pros, fprs) / fpr_max)


def seuil_optimal(labels, scores):
    """Seuil qui maximise le F1-score, sur un ensemble de calibration contenant des défauts (jamais le test final)."""
    precision, rappel, seuils = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * rappel[:-1] / np.maximum(precision[:-1] + rappel[:-1], 1e-12)
    meilleur = int(np.argmax(f1))
    return float(seuils[meilleur]), float(f1[meilleur])


def seuil_optimal_pixel(masques, cartes, max_pixels=2_000_000, graine=0):
    """Seuil de segmentation (pixel défectueux ou non) qui maximise le F1-score des pixels."""
    m, c = masques.ravel().astype(np.uint8), cartes.ravel()
    if len(m) > max_pixels:
        idx = np.random.default_rng(graine).choice(len(m), max_pixels, replace=False)
        m, c = m[idx], c[idx]
    return seuil_optimal(m, c)


def seuil_fpr(scores_normaux, fpr_cible=0.05):
    """Seuil non supervisé : au plus `fpr_cible` des écrous normaux de calibration le dépassent.

    Seuil = plus petite valeur telle que la part des scores normaux >= seuil soit <= fpr_cible
    (quantile d'ordre 1 - fpr_cible, méthode 'higher', décalé juste au-dessus des ex aequo).
    """
    s = np.sort(np.asarray(scores_normaux, dtype=np.float64))
    if len(s) == 0:
        raise ValueError("Aucun score normal pour calibrer le seuil")
    q = float(np.quantile(s, 1 - fpr_cible, method="higher"))
    if np.mean(s >= q) > fpr_cible:            # ex aequo au quantile : on passe juste au-dessus
        q = float(np.nextafter(q, np.inf))
    return q


def metriques_classification(labels, scores, seuil):
    """Décision « défectueux » si score >= seuil. Taux de faux positifs = FP / (FP + VN)."""
    labels = np.asarray(labels).astype(int)
    predictions = (np.asarray(scores) >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    specificite = vn / (vn + fp) if (vn + fp) else float("nan")
    rappel = vp / (vp + fn) if (vp + fn) else float("nan")
    return {
        "exactitude": float(accuracy_score(labels, predictions)),
        "exactitude_equilibree": float((specificite + rappel) / 2),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "rappel": float(rappel),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "taux_faux_positifs": float(fp / (fp + vn)) if (fp + vn) else float("nan"),
        "specificite": float(specificite),
        "matrice": [[int(vn), int(fp)], [int(fn), int(vp)]],
    }
