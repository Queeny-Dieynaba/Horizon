import os
import pandas as pd

PROC_DIR = "data/processed" if os.path.exists("data/processed") else "data/clean"

def test_fichiers_existent():
    fichiers = ["etudiants_clean.csv", "inscriptions_clean.csv", "activite_hebdo_clean.csv", "tutorat_clean.csv", "messages_clean.csv", "base_survie.csv"]
    for f in fichiers:
        assert os.path.exists(os.path.join(PROC_DIR, f)), f"Fichier manquant : {f}"

def test_identifiants_uniques():
    df = pd.read_csv(os.path.join(PROC_DIR, "base_survie.csv"))
    assert df["id_etudiant"].is_unique, "Doublons d'identifiants détectés dans base_survie.csv"

def test_bornes_survie():
    df = pd.read_csv(os.path.join(PROC_DIR, "base_survie.csv"))
    assert df["T"].between(1, 30).all(), "Valeurs de durée T hors de"
    assert df["E"].isin([0, 1]).all(), "Valeurs de l'événement E différentes de 0 ou 1"

def test_bornes_notes_et_age():
    df = pd.read_csv(os.path.join(PROC_DIR, "etudiants_clean.csv"))
    assert df["age"].between(17, 35).all(), "Âges hors de"
    assert df["note_bac"].between(10, 20).all(), "Notes du bac hors de"

def test_bornes_activite():
    df = pd.read_csv(os.path.join(PROC_DIR, "activite_hebdo_clean.csv"))
    assert df["semaine"].between(1, 30).all(), "Semaines hors de"
    assert df["devoirs_rendus"].between(0, 2).all(), "Devoirs rendus hors de"

def test_pseudonymisation_messages():
    df = pd.read_csv(os.path.join(PROC_DIR, "messages_clean.csv"))
    assert "texte" not in df.columns, "La colonne texte brut non anonymisée est encore présente !"
    assert "texte_pseudonymise" in df.columns, "Colonne texte_pseudonymise absente"
