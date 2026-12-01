"""Contrôle des livrables avant export, bilan des objectifs, archive versionnée.

Une archive marquée « VALIDEE » n'est créée que si toutes les étapes requises ont réussi et si les livrables
sont présents et cohérents. Sinon : exception, et au plus une archive de diagnostic nommée « ECHEC ».
"""
import datetime
import hashlib
import json
import os
import zipfile

import pandas as pd

from .config import SECTIONS_COMMUNES, lire_json, modeles_attendus, sauver_json
from .execution import ETAPES_REQUISES, lire_statut

CODE = ["src", "configs", "tests", "_commun.py", "preparer_donnees.py", "entrainer.py", "calibrer.py", "evaluer.py",
        "verifier_rechargement.py", "lancer_chaine.py", "app.py", "requirements.txt", "README.md", "AUDIT.md", "VALIDATION.md", "analyses"]


class LivrablesInvalides(RuntimeError):
    pass


def _fichiers_attendus(cfg):
    m, r = cfg["dossier_modeles"], cfg["dossier_resultats"]
    f = [os.path.join(m, "seuils.json")]
    for n in modeles_attendus(cfg):
        f += [os.path.join(m, n, "banque.pt" if n == "patchcore" else "poids.pt"), os.path.join(m, n, "config.json")]
        if n != "patchcore":
            f += [os.path.join(m, n, "historique.json"), os.path.join(r, f"courbe_perte_ae_{n.split('_', 1)[1]}.png")]
    f += [os.path.join(r, x) for x in (
        "verification_dataset.json", "partitions.json", "environnement.json", "declaration.json", "config_execution.json",
        "resultats.json", "tableau_resultats.csv", "auroc_par_type_de_defaut.csv", "scores_test_final.csv",
        "resume_resultats.md", "courbes_roc.png", "scores_et_confusion.png", "exemples_cartes.png",
        "verification_rechargement.json", "test_app.json")]
    return f


def verifier_livrables(cfg, dossier_journaux="journaux", etapes_requises=ETAPES_REQUISES):
    """Renvoie le rapport de contrôle (et l'écrit dans resultats/controle_livrables.json)."""
    m, r = cfg["dossier_modeles"], cfg["dossier_resultats"]
    attendus = modeles_attendus(cfg)
    controles = []

    def ajouter(nom, ok, detail=""):
        controles.append({"controle": nom, "ok": bool(ok), "detail": detail})

    def lire(chemin):
        try:
            return lire_json(chemin)
        except Exception as e:                      # fichier absent ou illisible : le contrôle échoue
            ajouter(f"lecture {os.path.basename(chemin)}", False, str(e))
            return None

    statut = lire_statut(dossier_journaux)["etapes"]
    for e in etapes_requises:
        code = statut.get(e, {}).get("code")
        ajouter(f"étape {e}", code == 0, "non lancée" if e not in statut else f"code {code}")
    manquants = [f for f in _fichiers_attendus(cfg) if not os.path.exists(f)]
    ajouter("fichiers attendus présents", not manquants, ", ".join(manquants))

    partitions = lire(os.path.join(r, "partitions.json"))
    if partitions:
        att = cfg["protocole"].get("effectifs_attendus")
        if not att:
            ajouter("effectifs du protocole", False, "contrôle désactivé (effectifs_attendus = null) : exécution de test")
        else:
            cles = list(att) if cfg["protocole"]["mode"] == "fpr" else [k for k in att if k != "test_final"]
            obtenus = {k: partitions["effectifs"].get(k, {}).get("total") for k in cles}
            ajouter("effectifs du protocole", obtenus == {k: att[k] for k in cles}, f"obtenus {obtenus}, attendus {att}")
    decl = lire(os.path.join(r, "declaration.json"))
    if decl:
        ajouter("modèles déclarés avant évaluation = modèles attendus", sorted(decl["modeles_compares"]) == sorted(attendus),
                f"déclarés {sorted(decl['modeles_compares'])}")
    seuils = lire(os.path.join(m, "seuils.json"))
    if seuils:
        ajouter("seuil calibré pour chaque modèle", all(n in seuils["modeles"] for n in attendus))
    res = lire(os.path.join(r, "resultats.json"))
    if res:
        ajouter("résultats pour chaque modèle attendu", sorted(res["resultats"]) == sorted(attendus), f"{sorted(res['resultats'])}")
    if partitions and os.path.exists(os.path.join(r, "scores_test_final.csv")):
        s = pd.read_csv(os.path.join(r, "scores_test_final.csv"))
        n = partitions["effectifs"]["test_final"]["total"]
        cols = [f"score_{x}" for x in attendus]
        ok = len(s) == n and all(c in s.columns for c in cols) and not s[[c for c in cols if c in s.columns]].isna().any().any()
        ajouter("scores par image complets", ok, f"{len(s)} lignes pour {n} images ; colonnes {cols}")
    rech = lire(os.path.join(r, "verification_rechargement.json"))
    if rech:
        ajouter("rechargement : chaque modèle attendu reproduit", rech.get("succes") is True
                and sorted(rech.get("modeles_attendus", [])) == sorted(attendus))
    app = lire(os.path.join(r, "test_app.json"))
    if app:
        ajouter("tests de l'application réussis", app.get("succes") is True, f"{app.get('reussis')}/{app.get('total')}")
    for e in ("preparation", "entrainement", "calibration", "evaluation", "rechargement", "tests_application"):
        chemin = os.path.join(r, "configs", f"{e}.json")
        if os.path.exists(chemin):
            autre = lire_json(chemin)["config"]
            diff = [x for x in SECTIONS_COMMUNES if autre.get(x) != cfg.get(x)]
            ajouter(f"configuration de l'étape {e} identique", not diff, ", ".join(diff))
        elif e in etapes_requises:
            ajouter(f"configuration de l'étape {e} enregistrée", False, "absente")
    if "patchcore" in attendus and os.path.exists(os.path.join(m, "patchcore", "config.json")):
        pc = lire_json(os.path.join(m, "patchcore", "config.json"))
        prov = pc.get("provenance_poids") or {}
        if pc.get("poids_backbone") == "imagenet":
            ajouter("poids ImageNet officiels vérifiés (SHA-256)", bool(prov.get("sha256")), str(prov.get("sha256")))
        else:
            ajouter("PatchCore avec poids ImageNet", False, f"poids_backbone = {pc.get('poids_backbone')} : exécution de test")

    rapport = {"date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "version": cfg["version"],
               "modeles_attendus": attendus, "succes": all(c["ok"] for c in controles), "controles": controles}
    sauver_json(rapport, os.path.join(r, "controle_livrables.json"))
    if res:
        sauver_json(bilan_objectifs(cfg, res, rech, app), os.path.join(r, "bilan_objectifs.json"))
    return rapport


def bilan_objectifs(cfg, res, rech, app):
    """Un état par objectif du cahier des charges : atteint, manqué ou non vérifiable (avec la raison)."""
    etat = lambda v: "non vérifiable" if v is None else ("atteint" if v else "manqué")
    bilan = {"version": cfg["version"], "materiel": res.get("execution", {}).get("materiel"), "modeles": {}}
    for n, o in res["objectifs"].items():
        bilan["modeles"][n] = {k: {**v, "etat": etat(v["atteint"])} for k, v in o.items()}
    if rech:
        obj = rech.get("objectif_reponse", {})
        bilan["reponse_application_2s"] = {**obj, "etat": etat(obj.get("atteint")),
                                           "par_modele_ms": {n: x.get("reponse_par_image_ms") for n, x in rech["methodes"].items()},
                                           "chargement_initial_ms": {n: x.get("chargement_initial_ms") for n, x in rech["methodes"].items()}}
    if app:
        bilan["reponse_application_streamlit"] = app.get("temps")
    return bilan


def _sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def archiver(cfg, destination=".", dossier_journaux="journaux", notebook=None, etapes_requises=ETAPES_REQUISES):
    """Crée projet_ecrous_v<version>_execution_<date>_VALIDEE.zip si et seulement si les contrôles passent.
    Sinon lève LivrablesInvalides (après avoir écrit une archive de diagnostic « ECHEC » avec les journaux)."""
    rapport = verifier_livrables(cfg, dossier_journaux, etapes_requises)
    horodatage = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    etiquette = "VALIDEE" if rapport["succes"] else "ECHEC_diagnostic"
    nom = f"projet_ecrous_v{cfg['version']}_execution_{horodatage}_{'-'.join(cfg['methodes'])}_{etiquette}.zip"
    os.makedirs(destination, exist_ok=True)
    chemin = os.path.join(destination, nom)
    contenus = [dossier_journaux, cfg["dossier_resultats"]] + ([] if not rapport["succes"] else
                                                               CODE + [cfg["dossier_modeles"], "exemples"])
    if notebook and os.path.exists(notebook):
        contenus.append(notebook)
    manifeste = {}
    with zipfile.ZipFile(chemin, "w", zipfile.ZIP_DEFLATED) as z:
        for c in contenus:
            if not os.path.exists(c):
                continue
            fichiers = [c] if os.path.isfile(c) else [os.path.join(d, f) for d, _, fs in os.walk(c) for f in fs
                                                      if "__pycache__" not in d]
            for f in sorted(fichiers):
                z.write(f)
                manifeste[f] = _sha256(f)
        z.writestr("MANIFESTE_sha256.json", json.dumps(manifeste, indent=1, ensure_ascii=False))
    print(f"Archive : {chemin} ({os.path.getsize(chemin) / 1e6:.1f} Mo, {len(manifeste)} fichiers)")
    if not rapport["succes"]:
        echecs = [f"{c['controle']} ({c['detail']})" for c in rapport["controles"] if not c["ok"]]
        raise LivrablesInvalides("Livrables non validés, archive de diagnostic seulement : " + " ; ".join(echecs))
    return chemin
