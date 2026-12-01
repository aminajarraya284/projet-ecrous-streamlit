"""Chargement de la configuration (fichier JSON + surcharges en ligne de commande), traces et cohérence."""
import copy
import datetime
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DEFAUT = os.path.join(RACINE, "configs", "defaut.json")
METHODES_POSSIBLES = ("autoencodeur", "patchcore")
# sections qui doivent être identiques d'une étape à l'autre d'une même exécution
SECTIONS_COMMUNES = ("version", "graine", "categorie", "methodes", "protocole", "autoencodeur", "patchcore")


def _fusionner(base, ajout):
    for cle, valeur in ajout.items():
        if isinstance(valeur, dict) and isinstance(base.get(cle), dict):
            _fusionner(base[cle], valeur)
        else:
            base[cle] = valeur
    return base


def _convertir(valeur):
    try:
        return json.loads(valeur)
    except (json.JSONDecodeError, TypeError):
        return valeur


def charger_config(chemin=None, surcharges=None):
    """Charge configs/defaut.json, puis le fichier `chemin`, puis les surcharges « a.b=valeur »."""
    with open(CONFIG_DEFAUT, encoding="utf-8") as f:
        cfg = json.load(f)
    if chemin and os.path.abspath(chemin) != CONFIG_DEFAUT:
        with open(chemin, encoding="utf-8") as f:
            _fusionner(cfg, json.load(f))
    for s in surcharges or []:
        cle, _, valeur = s.partition("=")
        noeud = cfg
        *parents, feuille = cle.split(".")
        for p in parents:
            noeud = noeud.setdefault(p, {})
        noeud[feuille] = _convertir(valeur)
    if cfg["protocole"]["mode"] not in ("fpr", "f1"):
        raise ValueError("protocole.mode doit valoir 'fpr' ou 'f1'")
    if not cfg.get("methodes") or any(m not in METHODES_POSSIBLES for m in cfg["methodes"]):
        raise ValueError(f"methodes doit être une liste non vide parmi {METHODES_POSSIBLES}")
    return cfg


def modeles_attendus(cfg):
    """Noms des modèles que cette exécution doit produire, calibrer, évaluer et vérifier."""
    noms = []
    if "autoencodeur" in cfg["methodes"]:
        noms += [f"autoencodeur_{v}" for v in cfg["autoencodeur"]["variantes"]]
    if "patchcore" in cfg["methodes"]:
        noms.append("patchcore")
    return noms


def enregistrer_config(cfg, etape):
    """Trace la configuration réellement utilisée par une étape (resultats/configs/<etape>.json)."""
    trace = {"etape": etape, "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
             "commande": [os.path.basename(sys.argv[0])] + sys.argv[1:], "config": cfg}
    sauver_json(trace, os.path.join(cfg["dossier_resultats"], "configs", f"{etape}.json"))


def verifier_coherence(cfg, etapes=("preparation", "entrainement", "calibration", "evaluation")):
    """Vérifie que les étapes déjà lancées ont utilisé les mêmes réglages que `cfg`. Lève ValueError sinon."""
    ecarts = []
    for etape in etapes:
        chemin = os.path.join(cfg["dossier_resultats"], "configs", f"{etape}.json")
        if not os.path.exists(chemin):
            continue
        autre = lire_json(chemin)["config"]
        ecarts += [f"{etape} : « {s} » différent" for s in SECTIONS_COMMUNES if autre.get(s) != cfg.get(s)]
    if ecarts:
        raise ValueError("Réglages incohérents entre étapes d'une même exécution : " + " ; ".join(ecarts))


def sauver_json(objet, chemin):
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(objet, f, indent=2, ensure_ascii=False)


def lire_json(chemin):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def copie(cfg):
    return copy.deepcopy(cfg)
