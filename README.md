# Projet 1 – Détection, Suivi et Comptage d’Objets avec YOLOv8  
**Cours : IA2 – Vision artificielle et reconnaissance de formes (420-1AB-TT)**  
**Session : Automne 2025**

---

## 🎯 Objectif du projet

Ce projet consiste à développer une application simple (Streamlit) capable de :

- détecter des objets dans une vidéo en utilisant **YOLOv8** (Ultralytics) ;
- suivre chaque objet avec un **ID unique** grâce à un tracker multi-objets ;
- compter automatiquement les objets détectés, par classe ;
- sauvegarder les résultats dans :
  - une **vidéo annotée** ;
  - un **fichier CSV** contenant toutes les détections ;
  - une **base de données SQLite** ;
- fournir une interface permettant de sélectionner une vidéo et de lancer l’analyse.

Les classes obligatoires du projet sont :

- **person**
- **car**
- **truck**
- **bicycle**

---

## 📂 Structure du projet

