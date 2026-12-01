"""Exécution contrôlée des étapes : code de sortie vérifié, journal complet conservé, statut enregistré.

Utilisé par le notebook et par lancer_chaine.py. Une étape qui échoue lève EtapeEchouee : dans le notebook,
« Tout exécuter » s'arrête là, et aucune archive validée n'est produite.
"""
import datetime
import json
import os
import subprocess
import sys
import time

ETAPES_REQUISES = ("verification_code", "preparation", "entrainement", "calibration", "evaluation",
                   "rechargement", "tests_application")


class EtapeEchouee(RuntimeError):
    pass


def _maintenant():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def lire_statut(dossier_journaux="journaux"):
    chemin = os.path.join(dossier_journaux, "statut.json")
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return {"etapes": {}}


def _ecrire_statut(statut, dossier_journaux):
    os.makedirs(dossier_journaux, exist_ok=True)
    with open(os.path.join(dossier_journaux, "statut.json"), "w", encoding="utf-8") as f:
        json.dump(statut, f, indent=2, ensure_ascii=False)


def nouvelle_execution(dossier_journaux="journaux", description=""):
    """Remet le statut à zéro : les étapes d'une exécution précédente ne comptent plus."""
    statut = {"debut": _maintenant(), "description": description, "etapes": {}}
    _ecrire_statut(statut, dossier_journaux)
    return statut


def etape(nom, commande, dossier_journaux="journaux", afficher=True, lignes_fin=None):
    """Lance `commande` (liste d'arguments), écrit tout le journal dans journaux/<nom>.log, affiche la sortie
    (en entier, ou seulement les `lignes_fin` dernières lignes) et lève EtapeEchouee si le code de sortie
    est non nul. Le statut réel est enregistré dans journaux/statut.json dans tous les cas."""
    os.makedirs(dossier_journaux, exist_ok=True)
    journal = os.path.join(dossier_journaux, f"{nom}.log")
    statut = lire_statut(dossier_journaux)
    debut = time.time()
    statut["etapes"][nom] = {"commande": commande, "debut": _maintenant(), "code": None, "journal": journal}
    _ecrire_statut(statut, dossier_journaux)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sortie = []
    with open(journal, "w", encoding="utf-8") as f:
        f.write(f"$ {' '.join(commande)}\n")
        proc = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        for ligne in proc.stdout:
            f.write(ligne)
            f.flush()
            sortie.append(ligne)
            if afficher and lignes_fin is None:
                print(ligne, end="", flush=True)
        code = proc.wait()
        f.write(f"\n[code de sortie : {code}]\n")
    if afficher and lignes_fin is not None:
        if len(sortie) > lignes_fin:
            print(f"[… {len(sortie) - lignes_fin} lignes masquées, journal complet : {journal}]")
        print("".join(sortie[-lignes_fin:]), end="")
    statut = lire_statut(dossier_journaux)
    statut["etapes"][nom].update({"code": code, "fin": _maintenant(), "duree_s": round(time.time() - debut, 1)})
    _ecrire_statut(statut, dossier_journaux)
    if afficher:
        print(f"\n=== {nom} : {'RÉUSSIE' if code == 0 else f'ÉCHEC (code {code})'} en {time.time() - debut:.0f} s "
              f"— journal complet : {journal}")
    if code != 0:
        raise EtapeEchouee(f"Étape « {nom} » échouée (code {code}). Les étapes suivantes ne doivent pas être "
                           f"lancées. Journal complet : {journal}")
    return code


def python(script, *arguments):
    """Commande pour lancer un script ou un module (« -m tests.x ») avec l'interpréteur courant."""
    return [sys.executable, *script.split(), *arguments]
