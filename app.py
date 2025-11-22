# Application Streamlit simple pour :
'''
- choisir une vidéo de trafic
- saisir les informations de l'utilisateur
- lancer l'analyse YOLOv8
- afficher les compteurs et la vidéo annotée
- proposer le téléchargement du CSV
'''


import streamlit as st
import os

from yolo_functions import (
    creer_base_si_absente,
    traiter_video
)

# Chemins de base
CHEMIN_DB = "traffic_yolo.db"         # fichier SQLite à la racine du projet
CHEMIN_MODELE = "yolov8n.pt"          # modèle YOLOv8 (à mettre à la racine du projet)
DOSSIER_DATA = "data"                 
DOSSIER_SORTIE_VIDEOS = "outputs_videos"
DOSSIER_SORTIE_CSV = "outputs_csv"


def main():
    st.title("Projet 1 – Détection et comptage d’objets avec YOLOv8")
    st.write("Cours : IA2 – Vision artificielle et reconnaissance de formes (420-1AB-TT)")
    st.write("Application Streamlit simple pour analyser des vidéos de trafic.")

    # S'assurer que la base existe
    creer_base_si_absente(CHEMIN_DB)

    # Créer les dossiers de sortie si nécessaire
    if not os.path.exists(DOSSIER_SORTIE_VIDEOS):
        os.makedirs(DOSSIER_SORTIE_VIDEOS, exist_ok=True)
    if not os.path.exists(DOSSIER_SORTIE_CSV):
        os.makedirs(DOSSIER_SORTIE_CSV, exist_ok=True)

    # Liste des vidéos disponibles dans data/
    if not os.path.exists(DOSSIER_DATA):
        st.error(f"Le dossier '{DOSSIER_DATA}' n'existe pas. Merci de le créer et d'y placer les vidéos.")
        return

    fichiers_video = [
        f for f in os.listdir(DOSSIER_DATA)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]

    if len(fichiers_video) == 0:
        st.warning("Aucune vidéo trouvée dans le dossier 'data/'. "
                   "Ajoutez par exemple 'HighwayTraffic.mp4' et 'RoadTraffic.mp4'.")
        return

    video_choisie = st.selectbox("Choisir une vidéo à analyser :", fichiers_video)

    st.subheader("Informations sur l'utilisateur")
    nom_user = st.text_input("Nom de l'utilisateur")
    email_user = st.text_input("Email")
    role_user = st.text_input("Rôle (ex. : étudiant, développeur)", value="étudiant")

    st.subheader("Paramètres de l'analyse")
    seuil_confiance = st.slider("Seuil de confiance YOLO", 0.1, 1.0, 0.5, 0.05)

    lancer = st.button("Lancer l'analyse")

    if lancer:
        if nom_user.strip() == "" or email_user.strip() == "":
            st.error("Merci de remplir au minimum le nom et l'email.")
            return

        chemin_video = os.path.join(DOSSIER_DATA, video_choisie)

        # Fichiers de sortie
        nom_sans_ext = os.path.splitext(video_choisie)[0]
        chemin_video_sortie = os.path.join(
            DOSSIER_SORTIE_VIDEOS,
            f"annotée_{nom_sans_ext}.mp4"
        )
        chemin_csv_sortie = os.path.join(
            DOSSIER_SORTIE_CSV,
            f"resultats_{nom_sans_ext}.csv"
        )

        with st.spinner("Analyse de la vidéo en cours..."):
            compteurs = traiter_video(
                chemin_modele=CHEMIN_MODELE,
                chemin_video=chemin_video,
                chemin_video_sortie=chemin_video_sortie,
                chemin_csv_sortie=chemin_csv_sortie,
                chemin_db=CHEMIN_DB,
                nom_user=nom_user,
                email_user=email_user,
                role_user=role_user,
                seuil_confiance=seuil_confiance,
                max_frames=300   # par exemple, ~10 secondes de vidéo
            )

        st.success("Analyse terminée !")

        st.subheader("Résultats du comptage")
        if compteurs:
            st.write(compteurs)
        else:
            st.write("Aucun objet détecté ou erreur de traitement.")

        # Affichage de la vidéo annotée
        if os.path.exists(chemin_video_sortie):
            st.subheader("Vidéo annotée")
            st.video(chemin_video_sortie)

        # Bouton pour télécharger le CSV
        if os.path.exists(chemin_csv_sortie):
            st.subheader("Fichier CSV des détections")
            with open(chemin_csv_sortie, "rb") as f:
                st.download_button(
                    label="Télécharger le fichier CSV",
                    data=f,
                    file_name=os.path.basename(chemin_csv_sortie),
                    mime="text/csv"
                )


if __name__ == "__main__":
    main()
