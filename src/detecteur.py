"""Détecteur prêt à l'emploi : recharge un modèle sauvegardé et analyse une image comme à l'évaluation."""
import os
import time

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from .autoencoder import predire_ae
from .config import lire_json
from .data import transformation_image
from .outils import choisir_device, synchroniser
from .visualisation import superposer

METHODES = ("patchcore", "autoencodeur")


class ImageInvalide(ValueError):
    pass


def ouvrir_image(source):
    """PIL.Image RGB 8 bits depuis un chemin, un fichier ouvert ou une image PIL (EXIF, 16 bits, alpha gérés)."""
    try:
        image = source if isinstance(source, Image.Image) else Image.open(source)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ImageInvalide(f"Fichier illisible comme image : {e}") from e
    image = ImageOps.exif_transpose(image)
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):          # 16 bits ou flottant -> 8 bits
        a = np.asarray(image, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        image = Image.fromarray(a.astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        fond = Image.new("RGB", image.size, (0, 0, 0))
        fond.paste(image.convert("RGBA"), mask=image.convert("RGBA").split()[-1])
        image = fond
    image = image.convert("RGB")
    if min(image.size) < 32:
        raise ImageInvalide(f"Image trop petite ({image.size[0]}×{image.size[1]} pixels)")
    return image


class DetecteurEcrous:
    def __init__(self, dossier_modeles="modeles", methode="patchcore", device=None, backbone=None, variante=None):
        """variante : variante d'autoencodeur à charger ; par défaut celle retenue à la calibration (seuils.json)."""
        if methode not in METHODES:
            raise ValueError(f"Méthode inconnue : {methode} (choix : {METHODES})")
        chemin_seuils = os.path.join(dossier_modeles, "seuils.json")
        if not os.path.exists(chemin_seuils):
            raise FileNotFoundError(f"{chemin_seuils} introuvable : entraîner puis calibrer les modèles d'abord.")
        debut_chargement = time.perf_counter()
        seuils = lire_json(chemin_seuils)
        self.device = device or choisir_device()
        self.methode = methode
        if methode == "patchcore":
            from .patchcore import PatchCore
            chemin = os.path.join(dossier_modeles, "patchcore", "banque.pt")
            if not os.path.exists(chemin):
                raise FileNotFoundError(f"{chemin} introuvable.")
            self.nom = "patchcore"
            self.modele = PatchCore.charger(chemin, device=self.device, backbone=backbone)
            self.transfo = transformation_image(self.modele.taille_entree, normaliser_imagenet=True)
        else:
            from .pipeline import charger_ae
            variante = variante or seuils.get("autoencodeur_retenu", {}).get("variante", "mse")
            self.nom = f"autoencodeur_{variante}"
            self.modele, info = charger_ae(dossier_modeles, variante, self.device)
            self.sigma = info["sigma_lissage"]
            self.transfo = transformation_image(info["taille_entree"], normaliser_imagenet=False)
        self.cfg = seuils["modeles"][self.nom]
        self.regle_seuil = self.cfg.get("regle", "")
        synchroniser(self.device)
        self.temps_chargement_ms = 1000 * (time.perf_counter() - debut_chargement)

    @torch.no_grad()
    def analyser(self, source):
        """Verdict, score, seuil, carte, superposition, temps d'inférence et temps total (ms)."""
        debut_total = time.perf_counter()
        image = ouvrir_image(source)
        x = self.transfo(image)[None].to(self.device)
        synchroniser(self.device)
        debut = time.perf_counter()
        if self.methode == "patchcore":
            carte, score = self.modele.predire(x)
        else:
            carte, score, _ = predire_ae(self.modele, x, self.sigma)
        synchroniser(self.device)
        temps_inference = 1000 * (time.perf_counter() - debut)
        carte = carte[0].cpu().numpy()
        score = float(score[0])
        defectueux = score >= self.cfg["seuil"]
        affichage = np.asarray(image.resize((carte.shape[1], carte.shape[0]), Image.BILINEAR))
        superposition = superposer(affichage, carte, self.cfg["carte_min"], self.cfg["carte_max"],
                                   seuil_contour=self.cfg["seuil_pixel"] if defectueux else None)
        return {"defectueux": bool(defectueux), "score": score, "seuil": float(self.cfg["seuil"]), "carte": carte,
                "superposition": superposition, "temps_inference_ms": temps_inference,
                "temps_total_ms": 1000 * (time.perf_counter() - debut_total), "device": str(self.device)}
