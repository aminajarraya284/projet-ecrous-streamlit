"""Méthode 2 : PatchCore (Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022).

Implémentation simplifiée, documentée :
1. Backbone WideResNet-50-2 (torchvision), poids ImageNet figés, mode évaluation.
2. Descripteurs des couches 2 (512 canaux, 28x28 pour une entrée 224) et 3 (1024 canaux, 14x14).
   Agrégation locale : moyenne 3x3 (pas 1) sur chaque carte. Alignement spatial : la couche 3 est
   agrandie à 28x28 (interpolation bilinéaire), puis concaténée -> 1536 valeurs par zone.
   (La publication réduit en plus la dimension par pooling adaptatif ; ce n'est pas fait ici.)
3. Banque mémoire : descripteurs des seules images normales d'entraînement, réduits par coreset
   glouton k-center calculé sur une projection aléatoire de dimension 128.
4. Score d'une zone : distance euclidienne au plus proche voisin dans la banque.
   Score de l'image : MAXIMUM des scores de zones. Simplification : la pondération du score
   d'image proposée dans la publication (équation 7) n'est pas appliquée.
5. Carte : scores 28x28 agrandis à la taille de sortie (bilinéaire) puis lissés (gaussien).
"""
import math
import os
import time

import numpy as np

import torch
import torch.nn.functional as F
from torchvision import models

from .data import IMAGENET_MEAN, IMAGENET_STD
from .outils import lisser, synchroniser

COUCHES_POSSIBLES = ("layer2", "layer3")
CANAUX = {"layer2": 512, "layer3": 1024}
REDUCTION = {"layer2": 8, "layer3": 16}


class PoidsNonConformes(RuntimeError):
    pass


_VERIFIES = {}


def verifier_fichier_poids(chemin):
    """Vérifie qu'un fichier de poids torchvision est l'original : son SHA-256 doit commencer par le code
    présent dans son nom (ex. wide_resnet50_2-95faca4d.pth). torchvision ne fait ce contrôle qu'au
    téléchargement : un fichier remplacé dans le cache serait sinon chargé sans avertissement."""
    import hashlib
    import re
    if chemin in _VERIFIES:
        return _VERIFIES[chemin]
    code = re.search(r"-([0-9a-f]{8,})\.pth$", os.path.basename(chemin))
    if not code:
        raise PoidsNonConformes(f"Nom de fichier sans code de contrôle : {chemin}")
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    empreinte = h.hexdigest()
    if not empreinte.startswith(code.group(1)):
        raise PoidsNonConformes(f"{chemin} n'est pas le fichier officiel (SHA-256 {empreinte[:16]}…, attendu "
                                f"{code.group(1)}…). Supprimez-le pour qu'il soit retéléchargé.")
    _VERIFIES[chemin] = {"fichier": os.path.basename(chemin), "sha256": empreinte}
    return _VERIFIES[chemin]


def charger_backbone(poids="imagenet"):
    """poids='imagenet' : poids officiels torchvision (téléchargés au premier appel, puis contrôlés) ;
    'aucun' : poids aléatoires reproductibles, pour les tests seulement."""
    if poids == "imagenet":
        w = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        modele = models.wide_resnet50_2(weights=w)
        chemin = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(w.url))
        modele.provenance_poids = {**verifier_fichier_poids(chemin), "source": w.url}
        return modele
    if poids != "aucun":
        raise ValueError(f"poids_backbone inconnu : {poids} (choix : imagenet, aucun)")
    etat = torch.random.get_rng_state()
    torch.manual_seed(0)                       # poids aléatoires mais identiques à chaque rechargement
    modele = models.wide_resnet50_2(weights=None)
    torch.random.set_rng_state(etat)
    modele.provenance_poids = {"fichier": None, "sha256": None, "source": "aléatoires (graine 0), tests uniquement"}
    return modele


class PatchCore:
    def __init__(self, couches=("layer2", "layer3"), ratio_coreset=0.1, dim_projection=128, taille_entree=224,
                 taille_sortie=256, sigma=4, device="cpu", backbone=None, poids_backbone="imagenet"):
        assert all(c in COUCHES_POSSIBLES for c in couches), f"Couches possibles : {COUCHES_POSSIBLES}"
        self.couches = tuple(couches)
        self.ratio_coreset = ratio_coreset
        self.dim_projection = dim_projection
        self.taille_entree = taille_entree
        self.taille_sortie = taille_sortie
        self.sigma = sigma
        self.device = device
        self.poids_backbone = poids_backbone
        self.backbone = (backbone if backbone is not None else charger_backbone(poids_backbone)).to(device).eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.banque = None
        self.nb_descripteurs_initial = None

    @property
    def dimension(self):
        return sum(CANAUX[c] for c in self.couches)

    @property
    def taille_grille(self):
        return self.taille_entree // min(REDUCTION[c] for c in self.couches)

    # ------------------------------------------------------------ descripteurs
    @torch.no_grad()
    def descripteurs(self, images):
        """(B, 3, 224, 224) normalisées ImageNet -> (B, D, 28, 28), dimensions vérifiées."""
        b = self.backbone
        x = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(images)))))
        sorties = {"layer2": b.layer2(x)}
        if "layer3" in self.couches:
            sorties["layer3"] = b.layer3(sorties["layer2"])
        cartes = []
        for c in self.couches:
            f = sorties[c]
            attendu = (CANAUX[c], self.taille_entree // REDUCTION[c], self.taille_entree // REDUCTION[c])
            assert tuple(f.shape[1:]) == attendu, f"{c} : {tuple(f.shape[1:])} au lieu de {attendu}"
            cartes.append(F.avg_pool2d(f, 3, 1, 1))
        g = self.taille_grille
        cartes = [F.interpolate(c, size=(g, g), mode="bilinear", align_corners=False) for c in cartes]
        return torch.cat(cartes, 1)

    # ------------------------------------------------------------ banque mémoire
    @torch.no_grad()
    def ajuster(self, loader):
        morceaux = []
        for images, *_ in loader:
            d = self.descripteurs(images.to(self.device))
            morceaux.append(d.permute(0, 2, 3, 1).reshape(-1, d.shape[1]))
        tous = torch.cat(morceaux)
        self.nb_descripteurs_initial = len(tous)
        n = max(1, int(math.ceil(self.ratio_coreset * len(tous))))
        print(f"  {len(tous)} descripteurs de dimension {tous.shape[1]} -> coreset de {n} ({100 * self.ratio_coreset:g} %)")
        self.banque = tous[self._coreset_glouton(tous, n)].contiguous()
        return self

    @torch.no_grad()
    def _coreset_glouton(self, descripteurs, n):
        if n >= len(descripteurs):
            return torch.arange(len(descripteurs), device=descripteurs.device)
        g = torch.Generator(device="cpu").manual_seed(0)
        projection = torch.randn(descripteurs.shape[1], self.dim_projection, generator=g).to(descripteurs.device)
        z = descripteurs @ projection
        choisis = torch.empty(n, dtype=torch.long, device=z.device)
        choisis[0] = 0
        dist_min = ((z - z[0]) ** 2).sum(1)
        for k in range(1, n):
            i = torch.argmax(dist_min)
            choisis[k] = i
            dist_min = torch.minimum(dist_min, ((z - z[i]) ** 2).sum(1))
        return choisis

    # ------------------------------------------------------------ inférence
    @torch.no_grad()
    def _plus_proche_voisin(self, requetes, taille_bloc=2048):
        return torch.cat([torch.cdist(requetes[i:i + taille_bloc], self.banque).min(1).values
                          for i in range(0, len(requetes), taille_bloc)])

    @torch.no_grad()
    def predire(self, images):
        if self.banque is None:
            raise RuntimeError("Appeler ajuster() ou charger() avant predire().")
        d = self.descripteurs(images.to(self.device))
        b, dim, h, w = d.shape
        zones = self._plus_proche_voisin(d.permute(0, 2, 3, 1).reshape(-1, dim)).reshape(b, 1, h, w)
        score = zones.flatten(1).max(1).values
        carte = F.interpolate(zones, size=(self.taille_sortie, self.taille_sortie), mode="bilinear", align_corners=False)
        return lisser(carte, self.sigma)[:, 0], score

    @torch.no_grad()
    def analyser_ensemble(self, loader):
        cartes, scores = [], []
        synchroniser(self.device)
        debut = time.perf_counter()
        for images, *_ in loader:
            carte, score = self.predire(images)
            cartes.append(carte.cpu().numpy())
            scores.append(score.cpu().numpy())
        synchroniser(self.device)
        return {"cartes": np.concatenate(cartes), "scores": np.concatenate(scores), "duree_s": time.perf_counter() - debut}

    # ------------------------------------------------------------ sauvegarde
    def config(self):
        return {"couches": list(self.couches), "ratio_coreset": self.ratio_coreset, "dim_projection": self.dim_projection,
                "taille_entree": self.taille_entree, "taille_sortie": self.taille_sortie, "sigma": self.sigma,
                "poids_backbone": self.poids_backbone,
                "provenance_poids": getattr(self.backbone, "provenance_poids", None)}

    def sauvegarder(self, chemin):
        torch.save({"banque": self.banque.half().cpu(), "config": self.config(),
                    "pretraitement": {"taille": self.taille_entree, "moyenne": list(IMAGENET_MEAN),
                                      "ecart_type": list(IMAGENET_STD), "interpolation": "bilinéaire"},
                    "nb_descripteurs_initial": self.nb_descripteurs_initial}, chemin)

    @classmethod
    def charger(cls, chemin, device="cpu", backbone=None):
        donnees = torch.load(chemin, map_location="cpu")
        config = dict(donnees["config"])
        provenance = config.pop("provenance_poids", None)
        modele = cls(device=device, backbone=backbone, **config)
        actuelle = getattr(modele.backbone, "provenance_poids", None)
        if provenance and actuelle and provenance.get("sha256") != actuelle.get("sha256"):
            raise PoidsNonConformes(f"La banque {chemin} a été construite avec d'autres poids de backbone "
                                    f"({provenance.get('sha256')}) que ceux chargés ({actuelle.get('sha256')}).")
        modele.banque = donnees["banque"].float().to(device)
        modele.nb_descripteurs_initial = donnees.get("nb_descripteurs_initial")
        return modele
