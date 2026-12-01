"""Application Streamlit : contrôle qualité d'écrous métalliques.

Lancement : streamlit run app.py   (modèles attendus dans modeles/, produits par entrainer.py)
"""
import glob
import os
import time

import streamlit as st
import torch
from PIL import Image

from src.detecteur import DetecteurEcrous, ImageInvalide, ouvrir_image

DOSSIER_MODELES = os.environ.get("DOSSIER_MODELES", "modeles")
DOSSIER_EXEMPLES = os.environ.get("DOSSIER_EXEMPLES", "exemples")
METHODES = {"PatchCore": ("patchcore", os.path.join(DOSSIER_MODELES, "patchcore", "banque.pt")),
            "Autoencodeur": ("autoencodeur", os.path.join(DOSSIER_MODELES, "seuils.json"))}

st.set_page_config(page_title="Contrôle qualité des écrous", page_icon="🔩", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle...")
def charger(dossier_modeles, methode):
    """Mis en cache par dossier ET méthode : changer de dossier de modèles recharge bien le modèle."""
    return DetecteurEcrous(dossier_modeles, methode)


st.title("Contrôle qualité automatique des écrous métalliques")
st.caption("Détection d'anomalies non supervisée (MVTec AD, metal_nut). Le score d'anomalie est une distance, "
           "pas une probabilité : seule sa comparaison au seuil a un sens.")

if not os.path.exists(os.path.join(DOSSIER_MODELES, "seuils.json")):
    st.error(f"Modèles introuvables dans « {DOSSIER_MODELES}/ ». Lancez « python entrainer.py » "
             "ou copiez le dossier modeles/ produit dans Colab à côté de app.py.")
    st.stop()

disponibles = [nom for nom, (_, chemin) in METHODES.items() if os.path.exists(chemin)]
with st.sidebar:
    st.header("Paramètres")
    choix = st.radio("Modèle", disponibles)
    st.write("Calcul sur :", "GPU" if torch.cuda.is_available() else "CPU (plus lent, résultats identiques)")
    exemples = sorted(glob.glob(os.path.join(DOSSIER_EXEMPLES, "*.png")))
    exemple = st.selectbox("Image d'exemple", ["(aucune)"] + [os.path.basename(e) for e in exemples]) if exemples else "(aucune)"

fichier = st.file_uploader("Photo de l'écrou (JPG ou PNG)", type=["png", "jpg", "jpeg"])
source = fichier if fichier is not None else (os.path.join(DOSSIER_EXEMPLES, exemple) if exemple != "(aucune)" else None)

if source is None:
    st.info("Chargez une image ou choisissez un exemple dans le panneau de gauche.")
    st.stop()

try:
    detecteur = charger(os.path.abspath(DOSSIER_MODELES), METHODES[choix][0])
except (FileNotFoundError, KeyError, RuntimeError) as e:
    st.error(f"Impossible de charger le modèle {choix} : {e}")
    st.stop()

debut = time.perf_counter()
try:
    r = detecteur.analyser(source)
except ImageInvalide as e:
    st.error(f"Image refusée : {e}")
    st.stop()
total_ms = 1000 * (time.perf_counter() - debut)

if r["defectueux"]:
    st.error(f"Écrou DÉFECTUEUX : score d'anomalie {r['score']:.5g} ≥ seuil {r['seuil']:.5g}")
else:
    st.success(f"Écrou NORMAL : score d'anomalie {r['score']:.5g} < seuil {r['seuil']:.5g}")

c1, c2 = st.columns(2)
if hasattr(source, "seek"):
    source.seek(0)
image = ouvrir_image(source)
c1.image(image, caption="Image analysée")
c2.image(Image.fromarray(r["superposition"]).resize(image.size), caption="Carte d'anomalie (contour blanc : zone jugée anormale)")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Score d'anomalie", f"{r['score']:.5g}")
m2.metric("Seuil", f"{r['seuil']:.5g}")
m3.metric("Inférence du modèle", f"{r['temps_inference_ms']:.0f} ms")
m4.metric("Traitement total", f"{total_ms:.0f} ms")
sens = ("distance du descripteur de zone le plus atypique à son plus proche voisin dans la banque d'écrous normaux"
        if detecteur.methode == "patchcore" else "erreur absolue de reconstruction maximale (carte lissée)")
st.caption(f"Score : {sens} ; plus il est élevé, plus l'écrou s'écarte des écrous normaux appris. "
           f"Seuil : {detecteur.regle_seuil}. Calcul sur {r['device']}. Le traitement total inclut la lecture de "
           f"l'image, le prétraitement et la carte superposée, mais pas le chargement initial du modèle "
           f"({detecteur.temps_chargement_ms:.0f} ms, fait une seule fois puis mis en cache).")
