# Fonctions utilitaires pour :
'''
- charger le modèle YOLOv8
- traiter une vidéo frame par frame
- faire le suivi (tracking) simple des objets
- compter les objets qui traversent une ligne virtuelle
- sauvegarder les détections dans un CSV
- enregistrer les informations dans une base SQLite
'''
import cv2
import numpy as np
from ultralytics import YOLO
import sqlite3
import pandas as pd
import os
import math
from datetime import datetime

# Classes que l'on veut détecter et compter (comme dans l'énoncé du projet)
CLASSES_INTERET = ['person', 'bicycle', 'car', 'truck']


# ---------------------------------------------------------------------
# 1. Gestion de la base de données SQLite
# ---------------------------------------------------------------------

def creer_base_si_absente(chemin_db):
    """
    Crée la base SQLite (fichier .db) et les tables si elles n'existent pas.
    """
    conn = sqlite3.connect(chemin_db)
    curseur = conn.cursor()

    # Table users : informations sur les utilisateurs de l’application
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nom TEXT,
            email TEXT,
            role TEXT
        );
    """)

    # Table videos : informations sur les vidéos analysées
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titre TEXT,
            chemin TEXT,
            fps REAL,
            date_ajout TEXT
        );
    """)

    # Table runs : une exécution d’analyse
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER,
            user_id INTEGER,
            date_lancement TEXT,
            modele_yolo TEXT,
            seuil_confiance REAL
        );
    """)

    # Table detection_events : chaque détection
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS detection_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            frame_index INTEGER,
            classe TEXT,
            x1 REAL,
            y1 REAL,
            x2 REAL,
            y2 REAL,
            track_id INTEGER
        );
    """)

    # Table count_summaries : statistiques finales
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS count_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            classe TEXT,
            direction TEXT,
            total INTEGER
        );
    """)

    conn.commit()
    conn.close()


def ajouter_user(conn, nom, email, role):
    curseur = conn.cursor()
    curseur.execute(
        "INSERT INTO users (nom, email, role) VALUES (?, ?, ?)",
        (nom, email, role)
    )
    conn.commit()
    return curseur.lastrowid


def ajouter_video(conn, titre, chemin, fps):
    curseur = conn.cursor()
    date_ajout = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    curseur.execute(
        "INSERT INTO videos (titre, chemin, fps, date_ajout) VALUES (?, ?, ?, ?)",
        (titre, chemin, fps, date_ajout)
    )
    conn.commit()
    return curseur.lastrowid


def ajouter_run(conn, video_id, user_id, modele_yolo, seuil_confiance):
    curseur = conn.cursor()
    date_lancement = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    curseur.execute(
        "INSERT INTO runs (video_id, user_id, date_lancement, modele_yolo, seuil_confiance) "
        "VALUES (?, ?, ?, ?, ?)",
        (video_id, user_id, date_lancement, modele_yolo, seuil_confiance)
    )
    conn.commit()
    return curseur.lastrowid


def inserer_detection(conn, run_id, frame_index, classe, x1, y1, x2, y2, track_id):
    curseur = conn.cursor()
    curseur.execute(
        "INSERT INTO detection_events (run_id, frame_index, classe, x1, y1, x2, y2, track_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, frame_index, classe, x1, y1, x2, y2, track_id)
    )
    conn.commit()


def inserer_count_summaries(conn, run_id, compteurs_par_classe):
    curseur = conn.cursor()
    for classe, total in compteurs_par_classe.items():
        # direction = 'global' (compte global par classe)
        curseur.execute(
            "INSERT INTO count_summaries (run_id, classe, direction, total) VALUES (?, ?, ?, ?)",
            (run_id, classe, 'global', int(total))
        )
    conn.commit()


# ---------------------------------------------------------------------
# 2. Chargement du modèle YOLO
# ---------------------------------------------------------------------

def charger_modele(chemin_modele):
    """
    Charge le modèle YOLOv8 à partir du fichier .pt.
    """
    modele = YOLO(chemin_modele)
    return modele


# ---------------------------------------------------------------------
# 3. Fonctions de tracking simple et de comptage
# ---------------------------------------------------------------------

def trouver_objet_existant(objets_suivis, nom_classe, cx, cy, distance_max=50):
    """
    Associe la détection à un objet existant (même classe, centre proche)
    ou retourne None si aucun objet ne correspond.
    """
    meilleur_id = None
    meilleure_distance = 1e9

    for objet in objets_suivis:
        if objet['classe'] == nom_classe:
            (ancien_cx, ancien_cy) = objet['centroid']
            dx = ancien_cx - cx
            dy = ancien_cy - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < meilleure_distance and dist < distance_max:
                meilleure_distance = dist
                meilleur_id = objet['id']

    return meilleur_id


# ---------------------------------------------------------------------
# 4. Traitement complet d'une vidéo
# ---------------------------------------------------------------------

def traiter_video(chemin_modele,
                  chemin_video,
                  chemin_video_sortie,
                  chemin_csv_sortie,
                  chemin_db,
                  nom_user,
                  email_user,
                  role_user,
                  seuil_confiance=0.5,
                  max_frames=None):
    """
    Traite la vidéo :
    - détection avec YOLOv8
    - tracking simple
    - comptage avec une ligne horizontale
    - sauvegarde vidéo annotée
    - sauvegarde CSV
    - enregistrement dans la base SQLite

    Retourne le dictionnaire des compteurs par classe.
    """

    # Charger le modèle
    modele = charger_modele(chemin_modele)
    noms_classes = modele.names  # dict : id -> nom de classe

    # Ouvrir la vidéo
    capture = cv2.VideoCapture(chemin_video)
    if not capture.isOpened():
        print("Erreur : impossible d'ouvrir la vidéo.")
        return {}

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 25.0  # valeur par défaut

    largeur = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Vidéo de sortie (annotée)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    dossier_sortie = os.path.dirname(chemin_video_sortie)
    if dossier_sortie != "" and not os.path.exists(dossier_sortie):
        os.makedirs(dossier_sortie, exist_ok=True)
    video_sortie = cv2.VideoWriter(chemin_video_sortie, fourcc, fps, (largeur, hauteur))

    # Ligne de comptage (horizontale, au milieu de l'image)
    ligne_y = hauteur // 2

    # Compteurs
    compteurs_par_classe = {
        'person': 0,
        'bicycle': 0,
        'car': 0,
        'truck': 0
    }

    # Liste des objets suivis
    objets_suivis = []
    prochain_id = 1

    # Liste pour construire le CSV
    lignes_csv = []

    # Connexion à la base de données
    conn = sqlite3.connect(chemin_db)

    # 1) Enregistrer l'utilisateur
    user_id = ajouter_user(conn, nom_user, email_user, role_user)

    # 2) Enregistrer la vidéo
    titre_video = os.path.basename(chemin_video)
    video_id = ajouter_video(conn, titre_video, chemin_video, fps)

    # 3) Enregistrer le "run" d'analyse
    nom_modele = os.path.basename(chemin_modele)
    run_id = ajouter_run(conn, video_id, user_id, nom_modele, float(seuil_confiance))

    frame_index = 0

    while True:
        reponse, image = capture.read()
        if not reponse:
            break

        # Détection YOLO sur la frame
        resultats = modele(image)
        resultat = resultats[0]  # une seule image à la fois

        if resultat.boxes is not None:
            boxes = resultat.boxes

            # Pour chaque détection
            for i in range(len(boxes)):
                box = boxes[i]
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if cls_id not in noms_classes:
                    continue

                nom_classe = noms_classes[cls_id]

                # On ne garde que les classes d'intérêt
                if nom_classe not in CLASSES_INTERET:
                    continue

                # Seuil de confiance
                if conf < seuil_confiance:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Centre du rectangle
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Chercher si cet objet correspond à un objet déjà suivi
                id_existant = trouver_objet_existant(objets_suivis, nom_classe, cx, cy)

                if id_existant is None:
                    # Nouvel objet
                    id_objet = prochain_id
                    prochain_id += 1
                    objet = {
                        'id': id_objet,
                        'classe': nom_classe,
                        'centroid': (cx, cy),
                        'cote_anterieur': None,
                        'deja_compte': False
                    }
                    objets_suivis.append(objet)
                else:
                    id_objet = id_existant
                    # Mettre à jour le centroid de l'objet existant
                    for objet in objets_suivis:
                        if objet['id'] == id_objet:
                            objet['centroid'] = (cx, cy)
                            break

                # Déterminer le côté par rapport à la ligne
                cote_actuel = 'haut' if cy < ligne_y else 'bas'

                # Récupérer l'objet courant dans la liste pour le comptage
                for objet in objets_suivis:
                    if objet['id'] == id_objet:
                        cote_anterieur = objet['cote_anterieur']

                        if cote_anterieur is None:
                            # Première fois qu'on voit cet objet
                            objet['cote_anterieur'] = cote_actuel
                        else:
                            # L'objet a déjà un côté
                            if cote_actuel != cote_anterieur and not objet['deja_compte']:
                                # L'objet a traversé la ligne
                                if nom_classe in compteurs_par_classe:
                                    compteurs_par_classe[nom_classe] += 1
                                objet['deja_compte'] = True
                        break

                # Dessiner la boîte et l'ID sur l'image
                texte = f"{nom_classe} #{id_objet}"
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, texte, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Enregistrer la détection dans la base
                inserer_detection(conn, run_id, frame_index, nom_classe, x1, y1, x2, y2, id_objet)

                # Ajouter la ligne pour le CSV
                lignes_csv.append({
                    'run_id': run_id,
                    'frame_index': frame_index,
                    'classe': nom_classe,
                    'x1': x1,
                    'y1': y1,
                    'x2': x2,
                    'y2': y2,
                    'track_id': id_objet,
                    'confiance': conf
                })

        # Dessiner la ligne de comptage
        cv2.line(image, (0, ligne_y), (largeur, ligne_y), (0, 0, 255), 2)

        # Afficher les compteurs en overlay
        y_texte = 30
        for classe, total in compteurs_par_classe.items():
            txt = f"{classe} : {total}"
            cv2.putText(image, txt, (10, y_texte),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_texte += 25

        # Écrire la frame annotée dans la vidéo de sortie
        video_sortie.write(image)

        frame_index += 1

        # 🔹 Limiter le nombre de frames analysées (optionnel, pour les tests)
        if max_frames is not None and frame_index >= max_frames:
            break

    # Fin de la vidéo
    capture.release()
    video_sortie.release()

    # Sauvegarde du CSV
    dossier_csv = os.path.dirname(chemin_csv_sortie)
    if dossier_csv != "" and not os.path.exists(dossier_csv):
        os.makedirs(dossier_csv, exist_ok=True)

    if len(lignes_csv) > 0:
        df = pd.DataFrame(lignes_csv)
    else:
        df = pd.DataFrame(columns=[
            'run_id', 'frame_index', 'classe',
            'x1', 'y1', 'x2', 'y2', 'track_id', 'confiance'
        ])

    df.to_csv(chemin_csv_sortie, index=False)

    # Enregistrer les totaux dans count_summaries
    inserer_count_summaries(conn, run_id, compteurs_par_classe)

    # Fermer la connexion à la base
    conn.close()

    # Retourner les compteurs pour l'affichage dans Streamlit
    return compteurs_par_classe
