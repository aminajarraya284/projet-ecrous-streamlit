"""Données MVTec AD (metal_nut) : localisation, vérification, partitions sauvegardées, jeux PyTorch."""
import glob
import os
import sys
import tarfile
import urllib.request
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CATEGORIE = "metal_nut"
HF_REPO = "foersben/mvtec-ad"   # copie publique de MVTec AD sur Hugging Face
URL_MVTEC_COMPLET = ("https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/"
                     "download/420938113-1629952094/mvtec_anomaly_detection.tar.xz")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NIVEAUX = ["", "*", "*/*"]       # profondeur de recherche des dossiers


# ---------------------------------------------------------------- fichiers
def lister_images(dossier):
    return sorted(glob.glob(os.path.join(dossier, "*.png")))


def chemin_masque(chemin_image, dossier_data):
    """Masque de vérité terrain associé à une image défectueuse."""
    defaut = os.path.basename(os.path.dirname(chemin_image))
    nom = os.path.splitext(os.path.basename(chemin_image))[0]
    for candidat in (f"{nom}_mask.png", f"{nom}.png"):
        chemin = os.path.join(dossier_data, "ground_truth", defaut, candidat)
        if os.path.exists(chemin):
            return chemin
    raise FileNotFoundError(f"Masque introuvable pour {chemin_image}")


# ---------------------------------------------------------------- localisation
def _chercher_dossier(bases, categorie):
    for base in bases:
        for niveau in NIVEAUX:
            for d in glob.glob(os.path.join(base, niveau, categorie)):
                if os.path.isdir(os.path.join(d, "train", "good")) and lister_images(os.path.join(d, "train", "good")):
                    return d
    return None


def _chercher_archive(bases, categorie):
    for base in bases:
        for niveau in NIVEAUX:
            for f in glob.glob(os.path.join(base, niveau, "*")):
                nom = os.path.basename(f).lower()
                if os.path.isfile(f) and (categorie in nom or "mvtec" in nom) \
                        and nom.endswith((".tar.xz", ".tar", ".tar.gz", ".tgz", ".zip")):
                    return f
    return None


def _extraire_membres(tar, dest, categorie):
    for membre in tar:
        if f"{categorie}/" in membre.name or membre.name.endswith(categorie):
            try:
                tar.extract(membre, dest, filter="data")
            except TypeError:  # Python < 3.12
                tar.extract(membre, dest)


def _extraire(archive, dest, categorie):
    print(f"Extraction de {archive} ...")
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest, [m for m in z.namelist() if f"{categorie}/" in m])
    else:
        with tarfile.open(archive) as tar:
            _extraire_membres(tar, dest, categorie)


def _telecharger_hf(dest, categorie):
    print("Téléchargement depuis Hugging Face (copie publique de MVTec AD)...")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
        from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=HF_REPO, repo_type="dataset",
                          allow_patterns=[f"{categorie}/*"], local_dir=dest)
    except Exception as e:  # réseau indisponible, dépôt modifié...
        print("  -> échec :", e)
        return None
    return _chercher_dossier([dest], categorie)


def _telecharger_officiel(dest, categorie):
    print("Téléchargement de l'archive officielle MVTec AD (4,9 Go, 5 à 15 minutes)...")
    print("Seule la catégorie", categorie, "est extraite.")
    os.makedirs(dest, exist_ok=True)
    try:
        with urllib.request.urlopen(URL_MVTEC_COMPLET) as reponse:
            with tarfile.open(fileobj=reponse, mode="r|xz") as tar:
                _extraire_membres(tar, dest, categorie)
    except Exception as e:
        print("  -> échec :", e)
        return None
    return _chercher_dossier([dest], categorie)


def trouver_dataset(categorie=CATEGORIE, dossier_extraction=None, telecharger=True):
    """Trouve le dataset (dossier ou archive déjà présents), sinon le télécharge.

    Ordre : dossier local -> archive locale -> Hugging Face -> archive officielle -> Google Drive.
    """
    en_colab = "google.colab" in sys.modules
    bases = ["/content"] if en_colab else [".", "data", "datasets"]
    dest = dossier_extraction or ("/content/data" if en_colab else "data")

    dossier = _chercher_dossier(bases + [dest], categorie)
    if dossier:
        return dossier
    archive = _chercher_archive(bases, categorie)
    if archive:
        _extraire(archive, dest, categorie)
        dossier = _chercher_dossier([dest], categorie)
        if dossier:
            return dossier
    if telecharger:
        dossier = _telecharger_hf(dest, categorie) or _telecharger_officiel(dest, categorie)
        if dossier:
            return dossier
    if en_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        drive_dir = "/content/drive/MyDrive"
        dossier = _chercher_dossier([drive_dir], categorie)
        if dossier:
            return dossier
        archive = _chercher_archive([drive_dir], categorie)
        if archive:
            _extraire(archive, dest, categorie)
            return _chercher_dossier([dest], categorie)
    raise FileNotFoundError(
        f"Dataset {categorie} introuvable. Télécharge '{categorie}.tar.xz' sur "
        "https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads, "
        "dépose-le dans le panneau Fichiers de Colab, puis relance la cellule.")




# ---------------------------------------------------------------- vérification du dataset
def verifier_dataset(dossier):
    """Contrôle la structure, les effectifs, les dimensions et l'alignement des masques.

    Lève une erreur si un masque manque, n'a pas la taille de son image ou n'est pas binaire.
    Renvoie un résumé (dict) à sauvegarder.
    """
    resume = {"dossier": os.path.abspath(dossier), "effectifs": {}, "tailles_images": {}, "modes": {}}
    train = lister_images(os.path.join(dossier, "train", "good"))
    if not train:
        raise FileNotFoundError(f"Aucune image dans {dossier}/train/good")
    resume["effectifs"]["train/good"] = len(train)
    types = sorted(d for d in os.listdir(os.path.join(dossier, "test")) if os.path.isdir(os.path.join(dossier, "test", d)))
    problemes = []
    for t in types:
        images = lister_images(os.path.join(dossier, "test", t))
        resume["effectifs"][f"test/{t}"] = len(images)
        for p in images:
            with Image.open(p) as im:
                taille, mode = im.size, im.mode
            resume["tailles_images"][str(taille)] = resume["tailles_images"].get(str(taille), 0) + 1
            resume["modes"][mode] = resume["modes"].get(mode, 0) + 1
            if t == "good":
                continue
            try:
                pm = chemin_masque(p, dossier)
            except FileNotFoundError as e:
                problemes.append(str(e)); continue
            with Image.open(pm) as m:
                if m.size != taille:
                    problemes.append(f"Masque {pm} de taille {m.size} au lieu de {taille}")
                valeurs = np.unique(np.asarray(m.convert("L")))
            if not set(valeurs.tolist()) <= {0, 255} and len(valeurs) > 2:
                problemes.append(f"Masque {pm} non binaire : valeurs {valeurs[:6]}")
            elif valeurs.max() == 0:
                problemes.append(f"Masque {pm} vide pour une image défectueuse")
    for p in train[:20]:
        with Image.open(p) as im:
            resume["tailles_images"][str(im.size)] = resume["tailles_images"].get(str(im.size), 0) + 1
    resume["types_test"] = types
    resume["problemes"] = problemes
    if problemes:
        raise ValueError("Dataset incohérent :\n" + "\n".join(problemes[:10]))
    return resume


# ---------------------------------------------------------------- partitions
def creer_partitions(dossier, protocole, graine=42):
    """Construit des partitions disjointes et reproductibles.

    Écrous normaux de train/good -> entraînement, validation (sélection du meilleur autoencodeur)
    et calibration normale (seuil à taux de faux positifs cible).

    Mode « fpr » (par défaut) : le test officiel entier sert de test final ; aucun de ses fichiers
    n'intervient dans l'apprentissage, la sélection ou le seuil.
    Mode « f1 » : le test officiel est coupé (stratifié) en une calibration avec défauts, servant au
    seuil F1 et à la sélection de variantes, et un test final indépendant. Protocole modifié par
    rapport à MVTec AD : les chiffres ne sont plus directement comparables à la littérature.
    """
    from sklearn.model_selection import train_test_split

    def rel(p):
        return os.path.relpath(p, dossier)

    normales = [(rel(p), 0, "good") for p in lister_images(os.path.join(dossier, "train", "good"))]
    rng = np.random.default_rng(graine)
    ordre = rng.permutation(len(normales))
    n_val = max(1, int(round(protocole["part_validation"] * len(normales))))
    n_cal = max(1, int(round(protocole["part_calibration_normale"] * len(normales))))
    val = [normales[i] for i in ordre[:n_val]]
    calib_normale = [normales[i] for i in ordre[n_val:n_val + n_cal]]
    train = [normales[i] for i in ordre[n_val + n_cal:]]

    test = []
    for t in sorted(os.listdir(os.path.join(dossier, "test"))):
        for p in lister_images(os.path.join(dossier, "test", t)):
            test.append((rel(p), 0 if t == "good" else 1, t))

    ensembles = {"train": train, "val": val, "calib_normale": calib_normale}
    avertissement = None
    if protocole["mode"] == "f1":
        types = [t for _, _, t in test]
        calib_test, test_final = train_test_split(test, test_size=1 - protocole["part_calibration_test"],
                                                  stratify=types, random_state=graine)
        ensembles["calib_test"] = sorted(calib_test)
        ensembles["test_final"] = sorted(test_final)
        avertissement = ("Protocole modifié : une partie du test officiel MVTec AD sert à calibrer le seuil F1. "
                         "Le test final est la partie restante ; les résultats ne sont pas comparables "
                         "à ceux publiés sur le test officiel complet.")
    else:
        ensembles["test_final"] = test
    ensembles = {k: [list(e) for e in v] for k, v in ensembles.items()}
    partitions = {"protocole": protocole, "graine": graine, "dossier_donnees": os.path.abspath(dossier),
                  "avertissement": avertissement, "ensembles": ensembles,
                  "effectifs": {k: {"total": len(v), "defectueuses": sum(e[1] for e in v)} for k, v in ensembles.items()}}
    verifier_partitions(partitions)
    return partitions


def verifier_partitions(partitions):
    """Aucun fichier ne doit apparaître dans deux ensembles ; apprentissage = normales uniquement."""
    vus = {}
    for nom, elements in partitions["ensembles"].items():
        for chemin, label, _ in elements:
            if chemin in vus:
                raise ValueError(f"Fuite de données : {chemin} est dans '{vus[chemin]}' et '{nom}'")
            vus[chemin] = nom
            if nom in ("train", "val", "calib_normale") and label != 0:
                raise ValueError(f"Image défectueuse dans l'ensemble '{nom}' : {chemin}")
    return True


def echantillons(partitions, nom, dossier=None):
    """Liste (chemin absolu, label, type) d'un ensemble des partitions."""
    base = dossier or partitions["dossier_donnees"]
    return [(os.path.join(base, c), l, t) for c, l, t in partitions["ensembles"][nom]]


# ---------------------------------------------------------------- jeux PyTorch
def transformation_image(taille, normaliser_imagenet):
    """Prétraitement unique, partagé par l'entraînement, l'évaluation et l'application."""
    etapes = [T.Resize((taille, taille), interpolation=T.InterpolationMode.BILINEAR, antialias=True), T.ToTensor()]
    if normaliser_imagenet:
        etapes.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(etapes)


transformation_inference = transformation_image


def charger_masque(chemin, taille):
    """Masque binaire (1, taille, taille) : interpolation au plus proche voisin, adaptée aux étiquettes."""
    m = Image.open(chemin).convert("L").resize((taille, taille), Image.NEAREST)
    return torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None]


class MVTecDataset(Dataset):
    """Renvoie (image, masque, label, indice). Masques toujours à `taille_masque` pour les métriques pixel."""

    def __init__(self, echantillons, dossier, taille=256, normaliser_imagenet=False, taille_masque=256):
        self.echantillons = echantillons
        self.dossier = dossier
        self.transfo_image = transformation_image(taille, normaliser_imagenet)
        self.taille_masque = taille_masque

    def __len__(self):
        return len(self.echantillons)

    def __getitem__(self, i):
        chemin, label, _ = self.echantillons[i]
        image = self.transfo_image(Image.open(chemin).convert("RGB"))
        if label == 0:
            masque = torch.zeros(1, self.taille_masque, self.taille_masque)
        else:
            masque = charger_masque(chemin_masque(chemin, self.dossier), self.taille_masque)
        return image, masque, label, i
