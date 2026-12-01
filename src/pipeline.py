"""Chaîne complète : préparation -> autoencodeur -> PatchCore -> calibration du seuil -> évaluation.

Chaque étape lit et écrit des fichiers (modeles/, resultats/) : elle peut être relancée seule.
Règle : le test final ne sert à rien d'autre qu'à la mesure finale (ni apprentissage, ni sélection,
ni seuil).
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .autoencoder import AutoencodeurConv, analyser_ensemble_ae, entrainer_autoencodeur, predire_ae
from .config import lire_json, modeles_attendus, sauver_json, verifier_coherence
from .data import MVTecDataset, creer_partitions, echantillons, trouver_dataset, verifier_dataset, verifier_partitions
from .metriques import (auroc_image, auroc_par_defaut, auroc_pixel, metriques_classification, score_pro,
                        seuil_fpr, seuil_optimal)
from .outils import choisir_device, environnement, mesurer_latence, regler_determinisme, taille_fichier_mo
from .patchcore import PatchCore, charger_backbone
from .visualisation import image_affichable, superposer


# ---------------------------------------------------------------- chemins et chargeurs
def chemins(cfg):
    m, r = cfg["dossier_modeles"], cfg["dossier_resultats"]
    os.makedirs(m, exist_ok=True)
    os.makedirs(r, exist_ok=True)
    return m, r


def charger_partitions(cfg):
    _, r = chemins(cfg)
    chemin = os.path.join(r, "partitions.json")
    if not os.path.exists(chemin):
        raise FileNotFoundError("Partitions absentes : lancer d'abord « python preparer_donnees.py ».")
    partitions = lire_json(chemin)
    if cfg.get("dossier_donnees"):                       # données déplacées (autre machine)
        partitions["dossier_donnees"] = os.path.abspath(cfg["dossier_donnees"])
    if not os.path.isdir(partitions["dossier_donnees"]):
        partitions["dossier_donnees"] = trouver_dataset(cfg["categorie"])
    verifier_partitions(partitions)
    return partitions


def chargeur(cfg, partitions, nom, taille, normaliser, melanger=False):
    dossier = partitions["dossier_donnees"]
    ds = MVTecDataset(echantillons(partitions, nom), dossier, taille=taille, normaliser_imagenet=normaliser,
                      taille_masque=cfg["evaluation"]["taille_cartes"])
    g = torch.Generator().manual_seed(cfg["graine"])
    return ds, DataLoader(ds, batch_size=cfg["autoencodeur"]["batch"], shuffle=melanger, generator=g,
                          num_workers=cfg["evaluation"]["workers"])


def _labels_types(partitions, nom):
    e = partitions["ensembles"][nom]
    return np.array([x[1] for x in e]), np.array([x[2] for x in e])


def _masques(ds):
    return np.stack([ds[i][1][0].numpy() > 0.5 for i in range(len(ds))])


# ---------------------------------------------------------------- 1. préparation
def preparer(cfg):
    _, r = chemins(cfg)
    dossier = cfg.get("dossier_donnees") or trouver_dataset(cfg["categorie"])
    print("Dataset :", dossier)
    resume = verifier_dataset(dossier)
    partitions = creer_partitions(dossier, cfg["protocole"], cfg["graine"])
    attendus = cfg["protocole"].get("effectifs_attendus")
    if attendus and cfg["protocole"]["mode"] == "fpr":
        obtenus = {k: partitions["effectifs"].get(k, {}).get("total") for k in attendus}
        ecarts = {k: (obtenus[k], v) for k, v in attendus.items() if obtenus[k] != v}
        if ecarts:
            raise ValueError(f"Effectifs inattendus (obtenu, attendu) : {ecarts}")
    resume["empreinte"] = empreinte_dataset(dossier)
    print("Empreinte du dataset :", resume["empreinte"]["sha256"][:16], f"({resume['empreinte']['fichiers']} fichiers)")
    sauver_json(resume, os.path.join(r, "verification_dataset.json"))
    sauver_json(partitions, os.path.join(r, "partitions.json"))
    sauver_json(environnement(), os.path.join(r, "environnement.json"))
    sauver_json(cfg, os.path.join(r, "config_utilisee.json"))
    sauver_json(declaration(cfg), os.path.join(r, "declaration.json"))
    print("Effectifs :", json.dumps(resume["effectifs"], ensure_ascii=False))
    print("Partitions :", json.dumps(partitions["effectifs"], ensure_ascii=False))
    if partitions["avertissement"]:
        print("ATTENTION :", partitions["avertissement"])
    return partitions


def empreinte_dataset(dossier):
    """SHA-256 de la liste triée (chemin relatif, SHA-256 du contenu) des images et masques : permet de vérifier
    que deux exécutions (Colab, local) ont utilisé exactement les mêmes fichiers."""
    import hashlib
    lignes = []
    for d, _, fs in os.walk(dossier):
        for f in sorted(fs):
            if f.lower().endswith(".png"):
                chemin = os.path.join(d, f)
                with open(chemin, "rb") as fh:
                    lignes.append(f"{os.path.relpath(chemin, dossier)} {hashlib.sha256(fh.read()).hexdigest()}")
    lignes.sort()
    return {"sha256": hashlib.sha256("\n".join(lignes).encode()).hexdigest(), "fichiers": len(lignes),
            "methode": "sha256 des lignes « chemin_relatif sha256_fichier » triées (fichiers .png)"}


def declaration(cfg):
    """Configurations comparées, déclarées AVANT tout entraînement (le test final ne sert à aucun choix)."""
    import datetime
    a, p = cfg["autoencodeur"], cfg["patchcore"]
    modeles = {}
    for nom in modeles_attendus(cfg):
        if nom.startswith("autoencodeur_"):
            v = nom.split("_", 1)[1]
            modeles[nom] = {"perte": "MSE" if v == "mse" else f"MSE + {a['lambda_ssim']} × (1 − SSIM)",
                            "epochs": a["epochs"], "lr": a["lr"],
                            "optimiseur": "Adam + décroissance cosinus" if a.get("ordonnanceur") else "Adam, sans ordonnanceur",
                            "batch": a["batch"], "taille": a["taille"], "sigma_lissage": a["sigma_lissage"],
                            "selection": "meilleure perte de validation (val, écrous normaux)"}
        else:
            modeles[nom] = {"backbone": "WideResNet-50-2", "poids": p["poids_backbone"], "couches": p["couches"],
                            "ratio_coreset": p["ratio_coreset"], "taille": p["taille"], "sigma_lissage": p["sigma_lissage"]}
    return {"version": cfg["version"], "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "modeles_compares": modeles,
            "seuil": (f"quantile {100 * (1 - cfg['protocole']['fpr_cible']):g} % des scores de calib_normale"
                      if cfg["protocole"]["mode"] == "fpr" else "F1 maximal sur calib_test (protocole modifié)"),
            "autoencodeur_pour_application": (a["variante_par_defaut"] if cfg["protocole"]["mode"] == "fpr"
                                              else "meilleure AUROC sur calib_test"),
            "regle": "le test final ne sert à aucun choix de seuil, d'hyperparamètre ou de variante"}


# ---------------------------------------------------------------- 2. autoencodeur
def entrainer_ae(cfg, variante):
    regler_determinisme(cfg["graine"])
    device = choisir_device()
    m, r = chemins(cfg)
    a = cfg["autoencodeur"]
    partitions = charger_partitions(cfg)
    _, train = chargeur(cfg, partitions, "train", a["taille"], False, melanger=True)
    _, val = chargeur(cfg, partitions, "val", a["taille"], False)
    lam = 0.0 if variante == "mse" else float(a["lambda_ssim"])
    print(f"Autoencodeur « {variante} » (lambda SSIM = {lam}) sur {device}")
    debut = time.time()
    modele, hist = entrainer_autoencodeur(train, val, device, epochs=a["epochs"], lr=a["lr"], lambda_ssim=lam,
                                          canaux_latents=a["canaux_latents"], ordonnanceur=a.get("ordonnanceur"))
    dossier = os.path.join(m, f"autoencodeur_{variante}")
    os.makedirs(dossier, exist_ok=True)
    torch.save(modele.state_dict(), os.path.join(dossier, "poids.pt"))
    info = {"variante": variante, "lambda_ssim": lam, "canaux_latents": a["canaux_latents"], "taille_entree": a["taille"],
            "sigma_lissage": a["sigma_lissage"], "epochs": a["epochs"], "lr": a["lr"], "batch": a["batch"],
            "ordonnanceur": a.get("ordonnanceur"),
            "meilleure_epoch": hist["meilleure_epoch"], "duree_entrainement_s": time.time() - debut,
            "nb_parametres": sum(p.numel() for p in modele.parameters()),
            "pretraitement": {"taille": a["taille"], "normalisation": "pixels dans [0, 1]", "interpolation": "bilinéaire"},
            "carte": "|x - x̂| moyennée sur les canaux, lissage gaussien", "score": "maximum de la carte"}
    sauver_json(info, os.path.join(dossier, "config.json"))
    sauver_json(hist, os.path.join(dossier, "historique.json"))
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(hist["train"]) + 1), hist["train"], label="entraînement")
    plt.plot(range(1, len(hist["val"]) + 1), hist["val"], label="validation")
    plt.axvline(hist["meilleure_epoch"], color="k", ls=":", label="meilleur modèle")
    plt.xlabel("Epoch"); plt.ylabel("Perte"); plt.yscale("log"); plt.legend(); plt.grid(alpha=.3)
    plt.title(f"Autoencodeur « {variante} » : courbes de perte")
    plt.savefig(os.path.join(r, f"courbe_perte_ae_{variante}.png"), dpi=150, bbox_inches="tight"); plt.close()
    print(f"  meilleur modèle : epoch {hist['meilleure_epoch']}, {info['duree_entrainement_s'] / 60:.1f} min")
    return dossier


def charger_ae(m, variante, device):
    dossier = os.path.join(m, f"autoencodeur_{variante}")
    info = lire_json(os.path.join(dossier, "config.json"))
    modele = AutoencodeurConv(info["canaux_latents"]).to(device)
    modele.load_state_dict(torch.load(os.path.join(dossier, "poids.pt"), map_location=device))
    return modele.eval(), info


# ---------------------------------------------------------------- 3. PatchCore
def entrainer_patchcore(cfg, ratio=None, backbone=None, nom="patchcore"):
    regler_determinisme(cfg["graine"])
    device = choisir_device()
    m, _ = chemins(cfg)
    p = cfg["patchcore"]
    partitions = charger_partitions(cfg)
    _, train = chargeur(cfg, partitions, "train", p["taille"], True)
    ratio = p["ratio_coreset"] if ratio is None else ratio
    debut = time.time()
    modele = PatchCore(couches=p["couches"], ratio_coreset=ratio, dim_projection=p["dim_projection"],
                       taille_entree=p["taille"], taille_sortie=cfg["evaluation"]["taille_cartes"],
                       sigma=p["sigma_lissage"], device=device, backbone=backbone, poids_backbone=p["poids_backbone"])
    modele.ajuster(train)          # banque mémoire : images normales d'entraînement uniquement
    dossier = os.path.join(m, nom)
    os.makedirs(dossier, exist_ok=True)
    modele.sauvegarder(os.path.join(dossier, "banque.pt"))
    info = {**modele.config(), "taille_banque": list(modele.banque.shape), "nb_descripteurs_initial": modele.nb_descripteurs_initial,
            "duree_construction_s": time.time() - debut, "taille_fichier_mo": taille_fichier_mo(os.path.join(dossier, "banque.pt")),
            "score_image": "maximum des distances au plus proche voisin (sans la pondération de la publication)"}
    sauver_json(info, os.path.join(dossier, "config.json"))
    print(f"  banque {tuple(modele.banque.shape)} en {info['duree_construction_s']:.0f} s ({info['taille_fichier_mo']:.1f} Mo)")
    return modele


def charger_patchcore(m, device, backbone=None, nom="patchcore"):
    return PatchCore.charger(os.path.join(m, nom, "banque.pt"), device=device, backbone=backbone)


# ---------------------------------------------------------------- analyse d'un ensemble
def _analyser(cfg, partitions, methode, modele, nom, sigma=None):
    if methode == "patchcore":
        ds, dl = chargeur(cfg, partitions, nom, cfg["patchcore"]["taille"], True)
        return ds, modele.analyser_ensemble(dl)
    ds, dl = chargeur(cfg, partitions, nom, cfg["autoencodeur"]["taille"], False)
    return ds, analyser_ensemble_ae(modele, dl, choisir_device(), sigma=cfg["autoencodeur"]["sigma_lissage"])


def _modeles(cfg, device):
    """Charge exactement les modèles attendus par la configuration ; un modèle manquant est une erreur."""
    m, _ = chemins(cfg)
    attendus = modeles_attendus(cfg)
    fichiers = {n: os.path.join(m, n, "banque.pt" if n == "patchcore" else "poids.pt") for n in attendus}
    manquants = [f for f in fichiers.values() if not os.path.exists(f)]
    if manquants:
        raise FileNotFoundError("Modèles attendus absents : " + ", ".join(manquants))
    modeles = {}
    for n in attendus:
        if n == "patchcore":
            modeles[n] = ("patchcore", charger_patchcore(m, device))
        else:
            modeles[n] = ("autoencodeur", charger_ae(m, n.split("_", 1)[1], device)[0])
    return modeles


# ---------------------------------------------------------------- 4. calibration du seuil
def calibrer(cfg):
    """Seuil de chaque modèle, sans jamais toucher au test final.

    Mode fpr : seuil = quantile des scores des écrous normaux de calibration (taux de faux positifs cible).
    Mode f1  : seuil = F1 maximal sur la calibration avec défauts (issue du test officiel, protocole modifié).
    Variante d'autoencodeur : choisie par AUROC sur la calibration avec défauts si elle existe ;
    sinon la variante pré-déclarée (configs : autoencodeur.variante_par_defaut) est gardée.
    """
    regler_determinisme(cfg["graine"])
    device = choisir_device()
    m, r = chemins(cfg)
    partitions = charger_partitions(cfg)
    mode, fpr_cible = cfg["protocole"]["mode"], cfg["protocole"]["fpr_cible"]
    seuils = {"mode": mode, "fpr_cible": fpr_cible, "modeles": {},
              "provenance": ("calib_normale : écrous normaux de train/good jamais vus à l'apprentissage"
                             if mode == "fpr" else "calib_test : moitié stratifiée du test officiel (protocole modifié)")}
    for nom, (methode, modele) in _modeles(cfg, device).items():
        _, res_n = _analyser(cfg, partitions, methode, modele, "calib_normale")
        entree = {"methode": methode, "n_calib_normale": int(len(res_n["scores"]))}
        if mode == "fpr":
            entree["seuil"] = seuil_fpr(res_n["scores"], fpr_cible)
            entree["regle"] = f"quantile {100 * (1 - fpr_cible):g} % des scores normaux de calibration"
        else:
            labels, _ = _labels_types(partitions, "calib_test")
            _, res_t = _analyser(cfg, partitions, methode, modele, "calib_test")
            entree["seuil"], entree["f1_calibration"] = seuil_optimal(labels, res_t["scores"])
            entree["auroc_calibration"] = auroc_image(labels, res_t["scores"])
            entree["regle"] = "F1 maximal sur calib_test"
        pixels = res_n["cartes"].ravel()
        entree["seuil_pixel"] = float(np.quantile(pixels, 0.999))      # contour affiché : 0,1 % de pixels normaux
        entree["carte_min"] = float(np.quantile(pixels, 0.01))
        entree["carte_max"] = float(max(np.quantile(pixels, 0.9999), entree["seuil"]) * 1.25)
        seuils["modeles"][nom] = entree
        print(f"  {nom} : seuil {entree['seuil']:.4f} ({entree['regle']})")

    variantes = [v for v in cfg["autoencodeur"]["variantes"] if f"autoencodeur_{v}" in seuils["modeles"]]
    if variantes:
        if mode == "f1":
            choix = max(variantes, key=lambda v: seuils["modeles"][f"autoencodeur_{v}"]["auroc_calibration"])
            raison = "meilleure AUROC sur calib_test"
        else:
            choix = cfg["autoencodeur"]["variante_par_defaut"] if cfg["autoencodeur"]["variante_par_defaut"] in variantes else variantes[0]
            raison = "variante pré-déclarée (aucun défaut disponible hors test final pour comparer)"
        seuils["autoencodeur_retenu"] = {"variante": choix, "raison": raison}
    sauver_json(seuils, os.path.join(m, "seuils.json"))
    return seuils


# ---------------------------------------------------------------- 5. évaluation sur le test final
NOMS = {"autoencodeur_mse": "Autoencodeur (MSE)", "autoencodeur_ssim": "Autoencodeur (MSE + SSIM)", "patchcore": "PatchCore"}


def evaluer(cfg, etude_coreset=True):
    import pandas as pd
    from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

    regler_determinisme(cfg["graine"])
    device = choisir_device()
    m, r = chemins(cfg)
    verifier_coherence(cfg)
    chemin_decl = os.path.join(r, "declaration.json")
    if not os.path.exists(chemin_decl):
        raise FileNotFoundError("declaration.json absent : relancer preparer_donnees.py (déclaration avant évaluation).")
    decl = lire_json(chemin_decl)
    if sorted(decl["modeles_compares"]) != sorted(modeles_attendus(cfg)):
        raise ValueError(f"Modèles évalués {modeles_attendus(cfg)} différents des modèles déclarés {list(decl['modeles_compares'])}")
    partitions = charger_partitions(cfg)
    seuils = lire_json(os.path.join(m, "seuils.json"))
    absents = [n for n in modeles_attendus(cfg) if n not in seuils["modeles"]]
    if absents:
        raise ValueError(f"Seuils absents pour {absents} : relancer la calibration.")
    labels, types = _labels_types(partitions, "test_final")
    modeles = _modeles(cfg, device)
    resultats, cartes_par = {}, {}
    for nom, (methode, modele) in modeles.items():
        ds, res = _analyser(cfg, partitions, methode, modele, "test_final")
        masques = _masques(ds)
        s = seuils["modeles"][nom]
        cls = metriques_classification(labels, res["scores"], s["seuil"])
        # latence : une image, après échauffement, même matériel pour toutes les méthodes
        x = ds[0][0][None].to(device)
        if methode == "patchcore":
            lat = mesurer_latence(lambda t: modele.predire(t), x, device, cfg["evaluation"]["latence_echauffement"],
                                  cfg["evaluation"]["latence_iterations"])
            taille = {"fichier_mo": taille_fichier_mo(os.path.join(m, "patchcore", "banque.pt")),
                      "banque": list(modele.banque.shape),
                      "parametres_backbone": sum(p.numel() for p in modele.backbone.parameters())}
        else:
            sigma = cfg["autoencodeur"]["sigma_lissage"]
            lat = mesurer_latence(lambda t: predire_ae(modele, t, sigma), x, device,
                                  cfg["evaluation"]["latence_echauffement"], cfg["evaluation"]["latence_iterations"])
            taille = {"fichier_mo": taille_fichier_mo(os.path.join(m, nom, "poids.pt")),
                      "parametres": sum(p.numel() for p in modele.parameters())}
        resultats[nom] = {"auroc_image": auroc_image(labels, res["scores"]), "auroc_pixel": auroc_pixel(masques, res["cartes"]),
                          "pro": score_pro(masques, res["cartes"]), "seuil": s["seuil"], **cls,
                          "auroc_par_defaut": auroc_par_defaut(labels, res["scores"], types), "latence": lat, "taille": taille,
                          "duree_lot_s": res["duree_s"]}
        cartes_par[nom] = (res, masques, ds)
        print(f"  {NOMS.get(nom, nom)} : AUROC image {resultats[nom]['auroc_image']:.3f} | rappel {cls['rappel']:.3f} "
              f"| FPR {cls['taux_faux_positifs']:.3f} | {lat['mediane_ms']:.1f} ms")

    # ---- tableaux
    lignes = []
    for nom, x in resultats.items():
        lignes.append({"Méthode": NOMS.get(nom, nom), "AUROC image": x["auroc_image"], "AUROC pixel": x["auroc_pixel"],
                       "PRO": x["pro"], "Précision": x["precision"], "Rappel": x["rappel"], "F1": x["f1"],
                       "Taux FP": x["taux_faux_positifs"], "Spécificité": x["specificite"],
                       "Latence médiane (ms)": x["latence"]["mediane_ms"], "Latence p95 (ms)": x["latence"]["p95_ms"],
                       "Taille (Mo)": x["taille"]["fichier_mo"]})
    tableau = pd.DataFrame(lignes).set_index("Méthode")
    par_defaut = pd.DataFrame({NOMS.get(n, n): x["auroc_par_defaut"] for n, x in resultats.items()}).T
    tableau.round(4).to_csv(os.path.join(r, "tableau_resultats.csv"))
    scores = pd.DataFrame({"chemin": [e[0] for e in partitions["ensembles"]["test_final"]], "label": labels, "type": types,
                           **{f"score_{n}": cartes_par[n][0]["scores"] for n in resultats}})
    scores.to_csv(os.path.join(r, "scores_test_final.csv"), index=False)
    objectifs = verifier_objectifs(resultats, device)
    par_defaut.round(4).to_csv(os.path.join(r, "auroc_par_type_de_defaut.csv"))
    execution = parametres_execution(cfg, m, device)
    sauver_json(execution, os.path.join(r, "config_execution.json"))
    sauver_json({"version": cfg["version"], "protocole": seuils["mode"], "fpr_cible": seuils["fpr_cible"],
                 "avertissement": partitions["avertissement"], "effectifs": partitions["effectifs"],
                 "autoencodeur_retenu": seuils.get("autoencodeur_retenu"), "objectifs": objectifs, "resultats": resultats,
                 "execution": execution, "environnement": environnement()}, os.path.join(r, "resultats.json"))

    # ---- figures
    noms = list(resultats)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for n in noms:
        fpr, tpr, _ = roc_curve(labels, cartes_par[n][0]["scores"])
        ax.plot(fpr, tpr, label=f"{NOMS.get(n, n)} ({resultats[n]['auroc_image']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=.4); ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbes ROC (test final)"); ax.legend(fontsize=9)
    fig.savefig(os.path.join(r, "courbes_roc.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(2, len(noms), figsize=(5.2 * len(noms), 8.5), squeeze=False)
    for k, n in enumerate(noms):
        s = cartes_par[n][0]["scores"]
        bords = np.histogram_bin_edges(s, bins=25)
        axes[0, k].hist(s[labels == 1], bins=bords, alpha=.6, color="tab:red", label="défectueux")
        axes[0, k].hist(s[labels == 0], bins=bords, alpha=.6, color="tab:green", label="normaux")
        axes[0, k].axvline(resultats[n]["seuil"], color="k", ls="--", label="seuil")
        axes[0, k].set_title(NOMS.get(n, n)); axes[0, k].set_xlabel("score d'anomalie"); axes[0, k].legend(fontsize=8)
        ConfusionMatrixDisplay(np.array(resultats[n]["matrice"]), display_labels=["normal", "défectueux"]).plot(
            ax=axes[1, k], colorbar=False, cmap="Blues")
        axes[1, k].set_xlabel("prédiction"); axes[1, k].set_ylabel("réalité")
        axes[1, k].set_title(f"FPR {resultats[n]['taux_faux_positifs']:.2f} · rappel {resultats[n]['rappel']:.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(r, "scores_et_confusion.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    _figure_exemples(cfg, seuils, cartes_par, labels, types, r, device)
    _figure_erreurs(seuils, cartes_par, labels, types, r)
    if etude_coreset and "patchcore" in modeles:
        _etude_coreset(cfg, partitions, modeles["patchcore"][1], labels, r)
    _resume_markdown(cfg, partitions, seuils, resultats, par_defaut, r, objectifs, execution)
    _copier_exemples(partitions, cfg)
    return resultats


def _copier_exemples(partitions, cfg, n=2):
    """Quelques images du test final pour l'application (dossier exemples/)."""
    import shutil
    dossier = os.path.join(os.path.dirname(os.path.abspath(cfg["dossier_modeles"])), "exemples")
    os.makedirs(dossier, exist_ok=True)
    vus = {}
    for c, _, t in partitions["ensembles"]["test_final"]:
        if vus.get(t, 0) < n:
            vus[t] = vus.get(t, 0) + 1
            shutil.copy(os.path.join(partitions["dossier_donnees"], c), os.path.join(dossier, f"{t}_{vus[t]}.png"))


def _figure_exemples(cfg, seuils, cartes_par, labels, types, r, device):
    """Original, reconstruction (autoencodeur retenu), cartes et masque réel : un exemple par type."""
    m, _ = chemins(cfg)
    retenu = seuils.get("autoencodeur_retenu", {}).get("variante")
    nom_ae = f"autoencodeur_{retenu}" if retenu else None
    ae = charger_ae(m, retenu, device)[0] if nom_ae in cartes_par else None
    colonnes = ["original"] + (["reconstruction", "carte autoencodeur"] if ae else []) + \
               (["carte PatchCore"] if "patchcore" in cartes_par else []) + ["masque réel"]
    indices = [int(np.where(types == t)[0][0]) for t in sorted(set(types), key=lambda t: (t != "good", t))]
    ref = cartes_par[nom_ae][2] if ae else cartes_par["patchcore"][2]
    norm = ref.transfo_image.transforms[-1].__class__.__name__ == "Normalize"
    fig, axes = plt.subplots(len(indices), len(colonnes), figsize=(3.1 * len(colonnes), 3.1 * len(indices)), squeeze=False)
    for li, i in enumerate(indices):
        x = ref[i][0]
        img = image_affichable(x, normalise_imagenet=norm)
        panneaux = [img]
        if ae:
            with torch.no_grad():
                _, _, rec = predire_ae(ae, x[None].to(device), cfg["autoencodeur"]["sigma_lissage"])
            s = seuils["modeles"][nom_ae]
            panneaux += [image_affichable(rec[0]), superposer(img, cartes_par[nom_ae][0]["cartes"][i], s["carte_min"], s["carte_max"],
                                                                seuil_contour=s["seuil_pixel"])]
        if "patchcore" in cartes_par:
            s = seuils["modeles"]["patchcore"]
            panneaux.append(superposer(img, cartes_par["patchcore"][0]["cartes"][i], s["carte_min"], s["carte_max"],
                                       seuil_contour=s["seuil_pixel"]))
        panneaux.append(cartes_par[list(cartes_par)[0]][1][i])
        for c, (p, t) in enumerate(zip(panneaux, colonnes)):
            axes[li, c].imshow(p, cmap="gray" if t == "masque réel" else None)
            axes[li, c].set_title(f"{t}" + (f" ({types[i]})" if c == 0 else ""), fontsize=9); axes[li, c].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(r, "exemples_cartes.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def _figure_erreurs(seuils, cartes_par, labels, types, r):
    """Faux positifs et défauts manqués de chaque méthode (au plus 4 de chaque)."""
    for n, (res, masques, ds) in cartes_par.items():
        s = seuils["modeles"][n]
        pred = res["scores"] >= s["seuil"]
        fp = [i for i in range(len(labels)) if pred[i] and labels[i] == 0][:4]
        fn = [i for i in range(len(labels)) if not pred[i] and labels[i] == 1][:4]
        cas = [(i, "faux positif") for i in fp] + [(i, "défaut manqué") for i in fn]
        if not cas:
            continue
        norm = ds.transfo_image.transforms[-1].__class__.__name__ == "Normalize"
        fig, axes = plt.subplots(1, len(cas), figsize=(3.2 * len(cas), 3.6), squeeze=False)
        for ax, (i, genre) in zip(axes[0], cas):
            img = image_affichable(ds[i][0], normalise_imagenet=norm)
            ax.imshow(superposer(img, res["cartes"][i], s["carte_min"], s["carte_max"], seuil_contour=s["seuil_pixel"]))
            ax.set_title(f"{types[i]} : {genre}\nscore {res['scores'][i]:.3g} / seuil {s['seuil']:.3g}", fontsize=8); ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(r, f"erreurs_{n}.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def _etude_coreset(cfg, partitions, pc_reference, labels, r):
    """Sensibilité au taux de coreset, mesurée sur le test final. N'a servi à AUCUN choix :
    le taux utilisé reste celui de la configuration (patchcore.ratio_coreset)."""
    import pandas as pd
    lignes = []
    for ratio in cfg["patchcore"]["etude_coreset"]:
        pc = entrainer_patchcore(cfg, ratio=ratio, backbone=pc_reference.backbone, nom=f"etude/patchcore_{ratio:g}")
        ds, res = _analyser(cfg, partitions, "patchcore", pc, "test_final")
        lignes.append({"Coreset (%)": 100 * ratio, "Taille banque": pc.banque.shape[0],
                       "AUROC image": auroc_image(labels, res["scores"]), "AUROC pixel": auroc_pixel(_masques(ds), res["cartes"]),
                       "Latence médiane (ms)": mesurer_latence(lambda t: pc.predire(t), ds[0][0][None].to(pc.device), pc.device,
                                                                3, 20)["mediane_ms"]})
    pd.DataFrame(lignes).round(4).to_csv(os.path.join(r, "etude_coreset.csv"), index=False)
    import shutil
    shutil.rmtree(os.path.join(cfg["dossier_modeles"], "etude"), ignore_errors=True)   # banques d'étude non conservées


def parametres_execution(cfg, m, device):
    """Paramètres réellement utilisés par cette exécution (référence pour les documents)."""
    modeles = {}
    for n in modeles_attendus(cfg):
        chemin = os.path.join(m, n, "config.json")
        modeles[n] = lire_json(chemin) if os.path.exists(chemin) else None
    return {"version": cfg["version"], "methodes": cfg["methodes"], "graine": cfg["graine"], "protocole": cfg["protocole"],
            "materiel": materiel(device), "modeles": modeles, "config": cfg}


def materiel(device):
    import platform
    infos = {"device": str(device), "processeur": platform.processor() or platform.machine(),
             "threads_torch": torch.get_num_threads(), "coeurs": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            infos["processeur"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    if str(device).startswith("cuda"):
        infos["gpu"] = torch.cuda.get_device_name(0)
    return infos


def verifier_objectifs(resultats, device):
    """Objectifs du cahier des charges, vérifiés par mesure (jamais supposés atteints)."""
    sur_gpu = str(device).startswith("cuda")
    objectifs = {}
    for n, x in resultats.items():
        objectifs[n] = {
            "auroc_image_95": {"mesure": x["auroc_image"], "atteint": x["auroc_image"] >= 0.95},
            "auroc_pixel_95": {"mesure": x["auroc_pixel"], "atteint": x["auroc_pixel"] >= 0.95},
            "rappel_95": {"mesure": x["rappel"], "atteint": x["rappel"] >= 0.95},
            "specificite_90": {"mesure": x["specificite"], "atteint": x["specificite"] >= 0.90},
            "inference_gpu_1s": {"mesure_p95_ms": x["latence"]["p95_ms"], "materiel": str(device),
                                 "atteint": (x["latence"]["p95_ms"] < 1000) if sur_gpu else None,
                                 "note": None if sur_gpu else "mesuré sur CPU : objectif GPU non vérifiable ici"},
        }
    return objectifs


def _resume_markdown(cfg, partitions, seuils, resultats, par_defaut, r, objectifs=None, execution=None):
    e = partitions["effectifs"]
    t = [f"# Résultats mesurés (version {cfg['version']})", "",
         f"Protocole : **{seuils['mode']}**" + (f" (taux de faux positifs cible {100 * seuils['fpr_cible']:g} %)" if seuils["mode"] == "fpr" else ""),
         f"Test final : {e['test_final']['total']} images dont {e['test_final']['defectueuses']} défectueuses.", ""]
    if partitions["avertissement"]:
        t += [f"> {partitions['avertissement']}", ""]
    t += ["| Méthode | AUROC image | AUROC pixel | PRO | Précision | Rappel | F1 | Spécificité | Taux FP | Latence médiane / p95 (ms) | Taille (Mo) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, x in resultats.items():
        t.append(f"| {NOMS.get(n, n)} | {x['auroc_image']:.3f} | {x['auroc_pixel']:.3f} | {x['pro']:.3f} | {x['precision']:.3f} | "
                 f"{x['rappel']:.3f} | {x['f1']:.3f} | {x['specificite']:.3f} | {x['taux_faux_positifs']:.3f} | "
                 f"{x['latence']['mediane_ms']:.1f} / {x['latence']['p95_ms']:.1f} | {x['taille']['fichier_mo']:.1f} |")
    t += ["", "AUROC image par type de défaut (images du défaut contre les normales du test final) :", "",
          "| Méthode | " + " | ".join(par_defaut.columns) + " |", "| --- |" + " --- |" * len(par_defaut.columns),
          *["| " + i + " | " + " | ".join(f"{v:.3f}" for v in row) + " |" for i, row in par_defaut.iterrows()], "",
          f"Autoencodeur retenu pour l'application : {seuils.get('autoencodeur_retenu')}", "",
          "Définitions : PRO = aire sous la courbe « recouvrement moyen par région de défaut » en fonction du taux de "
          "faux positifs pixel, de 0 à 30 %, divisée par 0,3 (chaque région connexe d'un masque compte autant). "
          "Latence = inférence sur une image (lot de 1), après échauffement, GPU synchronisé ; à ne pas confondre "
          "avec le temps par image calculé sur un lot de 16 en v1. Les métriques globales portent sur toutes les "
          "images du test final réunies.", ""]
    if objectifs:
        t += ["Objectifs du cahier des charges (mesurés) :", "",
              "| Méthode | AUROC image ≥ 0,95 | AUROC pixel ≥ 0,95 | Rappel ≥ 0,95 | Spécificité ≥ 0,90 | Inférence GPU < 1 s (p95) |",
              "| --- | --- | --- | --- | --- | --- |"]
        f = lambda v: "non vérifiable (CPU)" if v is None else ("atteint" if v else "MANQUÉ")
        for n, o in objectifs.items():
            t.append(f"| {NOMS.get(n, n)} | {f(o['auroc_image_95']['atteint'])} | {f(o['auroc_pixel_95']['atteint'])} | "
                     f"{f(o['rappel_95']['atteint'])} | {f(o['specificite_90']['atteint'])} | {f(o['inference_gpu_1s']['atteint'])} |")
        t += ["", "La réponse de l'application (< 2 s par image, hors chargement initial) est mesurée par "
              "verifier_rechargement.py et tests/test_app.py, puis reportée dans bilan_objectifs.json.", ""]
    if execution:
        mat = execution["materiel"]
        t += ["## Paramètres de cette exécution", "",
              f"Version {execution['version']} ; méthodes : {', '.join(execution['methodes'])} ; graine {execution['graine']} ; "
              f"matériel : {mat['device']} ({mat.get('gpu') or mat['processeur']}, {mat['threads_torch']} threads).", ""]
        for n, info in execution["modeles"].items():
            if not info:
                continue
            if n == "patchcore":
                t.append(f"- {NOMS.get(n, n)} : poids {info.get('poids_backbone')} "
                         f"(sha256 {str(info.get('provenance_poids', {}).get('sha256', 'non vérifié'))[:16]}…), couches "
                         f"{info.get('couches')}, coreset {info.get('ratio_coreset')}, banque {info.get('taille_banque')}.")
            else:
                t.append(f"- {NOMS.get(n, n)} : {info['epochs']} epochs, Adam lr {info['lr']} "
                         f"{'avec décroissance cosinus' if info.get('ordonnanceur') else 'sans ordonnanceur'}, lots de "
                         f"{info['batch']}, lambda SSIM {info['lambda_ssim']}, meilleur modèle à l'epoch {info['meilleure_epoch']} "
                         f"(selon la perte de validation), entraînement {info['duree_entrainement_s'] / 60:.1f} min.")
        t += ["", "## Différences avec la v1 (à lire avant de comparer les chiffres)", "",
              "- Seuil : v1 = F1 maximal sur 57 images du test ; v2 = quantile des scores de 22 écrous normaux de calibration "
              "(taux de faux positifs visé), test officiel entier réservé à la mesure.",
              "- Données d'apprentissage : v1 = 198 normales (banque PatchCore sur 220) ; v2 = 176 normales (22 en validation, 22 en calibration).",
              "- Autoencodeur : v1 = MSE + SSIM, 100 epochs, décroissance cosinus, carte d'erreur L2 ; v2 = variantes MSE et "
              "MSE + SSIM, 40 epochs, Adam sans ordonnanceur, carte d'erreur absolue.",
              "- Latence : v1 = temps moyen par image sur des lots de 16 ; v2 = une image à la fois, médiane et 95e centile.", ""]
    with open(os.path.join(r, "resume_resultats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(t))
