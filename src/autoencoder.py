"""Méthode 1 : autoencodeur convolutif entraîné uniquement sur des écrous normaux.

Dimensions (vérifiées par tests/verifications.py) :
  encodeur  3x256x256 -> 32x128x128 -> 64x64x64 -> 128x32x32 -> 256x16x16 -> 128x8x8 (espace latent)
  décodeur  128x8x8 -> 256x16x16 -> 128x32x32 -> 64x64x64 -> 32x128x128 -> 3x256x256 (Sigmoid)
Les 256 canaux sont ceux de l'avant-dernière couche (16x16) ; la dernière convolution les réduit à 128.
Nombre de paramètres : 2 430 915.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .outils import lisser, synchroniser

NB_PARAMETRES_ATTENDU = 2_430_915


def _bloc_descente(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True))


def _bloc_montee(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class AutoencodeurConv(nn.Module):
    def __init__(self, canaux_latents=128):
        super().__init__()
        self.encodeur = nn.Sequential(
            _bloc_descente(3, 32), _bloc_descente(32, 64), _bloc_descente(64, 128), _bloc_descente(128, 256),
            nn.Conv2d(256, canaux_latents, 4, 2, 1))
        self.decodeur = nn.Sequential(
            _bloc_montee(canaux_latents, 256), _bloc_montee(256, 128), _bloc_montee(128, 64), _bloc_montee(64, 32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decodeur(self.encodeur(x))


# ---------------------------------------------------------------- SSIM
def _fenetre_gaussienne(taille, sigma, canaux, device):
    coords = torch.arange(taille, dtype=torch.float32, device=device) - taille // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].expand(canaux, 1, taille, taille).contiguous()


def carte_ssim(x, y, taille=11, sigma=1.5):
    """SSIM locale (Wang et al., 2004) pour des images dans [0, 1] ; 1 = identique."""
    c = x.shape[1]
    w = _fenetre_gaussienne(taille, sigma, c, x.device)
    pad = taille // 2
    mu_x, mu_y = F.conv2d(x, w, padding=pad, groups=c), F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def perte_reconstruction(x, rec, lambda_ssim=0.0):
    """Variante « mse » : MSE. Variante « ssim » : MSE + lambda x (1 - SSIM)."""
    perte = F.mse_loss(rec, x)
    if lambda_ssim > 0:
        perte = perte + lambda_ssim * (1 - carte_ssim(x, rec).mean())
    return perte


# ---------------------------------------------------------------- entraînement
def entrainer_autoencodeur(train_loader, val_loader, device, epochs=40, lr=1e-3, lambda_ssim=0.0,
                           canaux_latents=128, afficher_tous=5, ordonnanceur=None):
    """Adam (ordonnanceur=None, défaut v2) ou Adam + décroissance cosinus (ordonnanceur='cosinus', réglage v1) ;
    le meilleur modèle (perte de validation minimale) est conservé."""
    if ordonnanceur not in (None, "cosinus"):
        raise ValueError(f"ordonnanceur inconnu : {ordonnanceur} (choix : null, 'cosinus')")
    modele = AutoencodeurConv(canaux_latents).to(device)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    planificateur = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=epochs) if ordonnanceur else None
    historique = {"train": [], "val": [], "meilleure_epoch": None}
    meilleur, meilleure_perte = None, float("inf")
    for epoch in range(1, epochs + 1):
        modele.train()
        total, n = 0.0, 0
        for images, *_ in train_loader:
            images = images.to(device)
            perte = perte_reconstruction(images, modele(images), lambda_ssim)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            total += perte.item() * len(images)
            n += len(images)
        historique["train"].append(total / n)
        if planificateur:
            planificateur.step()
        modele.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for images, *_ in val_loader:
                images = images.to(device)
                total += perte_reconstruction(images, modele(images), lambda_ssim).item() * len(images)
                n += len(images)
        historique["val"].append(total / n)
        if historique["val"][-1] < meilleure_perte:
            meilleure_perte = historique["val"][-1]
            meilleur = copy.deepcopy(modele.state_dict())
            historique["meilleure_epoch"] = epoch
        if epoch == 1 or epoch % afficher_tous == 0 or epoch == epochs:
            print(f"  epoch {epoch:3d}/{epochs} | perte train {historique['train'][-1]:.5f} | val {historique['val'][-1]:.5f}")
    modele.load_state_dict(meilleur)
    modele.eval()
    return modele, historique


# ---------------------------------------------------------------- inférence
@torch.no_grad()
def predire_ae(modele, images, sigma=4):
    """Carte = |x - x̂| moyennée sur les 3 canaux, lissage gaussien (sigma=0 : aucun) ; score = maximum."""
    rec = modele(images)
    erreur = (images - rec).abs().mean(1, keepdim=True)
    carte = lisser(erreur, sigma)[:, 0]
    return carte, carte.flatten(1).max(1).values, rec


@torch.no_grad()
def analyser_ensemble_ae(modele, loader, device, sigma=4):
    """Cartes (N, H, W) et scores (N,) d'un ensemble ; temps total de calcul en secondes."""
    modele.eval()
    cartes, scores = [], []
    synchroniser(device)
    debut = time.perf_counter()
    for images, *_ in loader:
        carte, score, _ = predire_ae(modele, images.to(device), sigma)
        cartes.append(carte.cpu().numpy())
        scores.append(score.cpu().numpy())
    synchroniser(device)
    return {"cartes": np.concatenate(cartes), "scores": np.concatenate(scores), "duree_s": time.perf_counter() - debut}
