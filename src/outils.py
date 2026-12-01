"""Fonctions utilitaires communes."""
import random
import time

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur


def choisir_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def fixer_graine(graine=42):
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


def lisser(cartes, sigma=4):
    """Lissage gaussien de cartes d'anomalie (B, 1, H, W) : réduit le bruit pixel à pixel."""
    if sigma <= 0:
        return cartes
    noyau = 2 * int(round(4 * sigma)) + 1
    return gaussian_blur(cartes, kernel_size=[noyau, noyau], sigma=[sigma, sigma])


def synchroniser(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


class Chrono:
    """Mesure du temps d'analyse (GPU synchronisé)."""

    def __init__(self, device):
        self.device = device
        self.total = 0.0

    def __enter__(self):
        synchroniser(self.device)
        self.debut = time.perf_counter()
        return self

    def __exit__(self, *args):
        synchroniser(self.device)
        self.total += time.perf_counter() - self.debut


def regler_determinisme(graine=42):
    """Graines + cuDNN déterministe. Limite : certaines opérations GPU (interpolation, cdist) restent
    non déterministes ; deux exécutions peuvent différer à la 4e décimale près."""
    fixer_graine(graine)
    torch.cuda.manual_seed_all(graine)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environnement():
    """Versions des bibliothèques et matériel, à sauvegarder avec les résultats."""
    import platform
    import sys
    infos = {"python": sys.version.split()[0], "plateforme": platform.platform(), "torch": torch.__version__,
             "cuda_disponible": torch.cuda.is_available(),
             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for nom in ("torchvision", "numpy", "scipy", "sklearn", "PIL", "matplotlib", "pandas", "streamlit"):
        try:
            module = __import__(nom)
            infos[nom] = getattr(module, "__version__", "?")
        except ImportError:
            infos[nom] = None
    return infos


@torch.no_grad()
def mesurer_latence(fonction, entree, device, echauffement=10, iterations=50):
    """Latence d'une inférence sur UNE image (lot de 1), après échauffement, GPU synchronisé.
    Renvoie moyenne, médiane et 95e centile en millisecondes."""
    for _ in range(echauffement):
        fonction(entree)
    mesures = []
    for _ in range(iterations):
        synchroniser(device)
        debut = time.perf_counter()
        fonction(entree)
        synchroniser(device)
        mesures.append(1000 * (time.perf_counter() - debut))
    m = np.asarray(mesures)
    return {"moyenne_ms": float(m.mean()), "mediane_ms": float(np.median(m)), "p95_ms": float(np.percentile(m, 95)),
            "iterations": iterations, "echauffement": echauffement, "device": str(device)}


def taille_fichier_mo(chemin):
    import os
    return os.path.getsize(chemin) / 1e6
