"""Affichage des cartes d'anomalie."""
import numpy as np
from matplotlib import cm
from scipy import ndimage

from .data import IMAGENET_MEAN, IMAGENET_STD


def image_affichable(tenseur, normalise_imagenet=False):
    """Tenseur (3, H, W) -> tableau (H, W, 3) dans [0, 1]."""
    img = tenseur.detach().cpu().numpy().transpose(1, 2, 0)
    if normalise_imagenet:
        img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)


def superposer(image, carte, vmin, vmax, alpha=0.45, seuil_contour=None):
    """Superpose la carte d'anomalie (colormap jet) sur l'image ; contour blanc des zones > seuil."""
    image = np.asarray(image, dtype=np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    if image.shape[:2] != carte.shape:                       # aligne l'image sur la carte
        from PIL import Image
        image = np.asarray(Image.fromarray((image * 255).astype(np.uint8)).resize(carte.shape[::-1], Image.BILINEAR),
                           dtype=np.float32) / 255.0
    norm = np.clip((carte - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    couleur = cm.jet(norm)[..., :3]
    sortie = (1 - alpha) * image + alpha * couleur
    if seuil_contour is not None:
        zone = carte >= seuil_contour
        if zone.any():
            contour = zone & ~ndimage.binary_erosion(zone, iterations=2)
            sortie[contour] = 1.0
    return (np.clip(sortie, 0, 1) * 255).astype(np.uint8)
