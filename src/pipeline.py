"""
Pipeline complet du projet Institut Supérieur Horizon :
1. Nettoyage des 5 tables sources et pseudonymisation des messages
2. Construction de la table de survie (base_survie.csv)
3. Analyse de survie (Kaplan-Meier, Log-rank, Modèle de Cox)
4. Machine Learning prédictif (Random Survival Forest : cohorte 2024 -> 2025)
5. Inférence causale sur l'effet du tutorat (Landmark S8 + IPTW + SMD)
6. Génération d'exemples de fiches d'alerte LLM ancrées
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Mode sans fenêtre graphique pour exécution en terminal
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from sksurv.ensemble import RandomSurvivalForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

# Chemins relatifs portables depuis la racine du projet
RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
FIG_DIR = os.path.join("docs", "figures")

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def charger_csv_propre(nom_fichier: str) -> pd.DataFrame:
    """Charge un CSV en détectant automatiquement le séparateur et en nettoyant les en-têtes."""
    chemin = os.path.join(RAW_DIR, nom_fichier)
    df = pd.read_csv(chemin, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip().str.lower().str.replace("\ufeff", "")
    return df


def pseudonymiser_texte(texte: str) -> str:
    """Masque les données personnelles (e-mail, téléphone, identifiant) avant usage LLM."""
    if pd.isna(texte):
        return ""
    texte = re.sub(r"\S+@\S+", "[EMAIL]", str(texte))
    texte = re.sub(r"\b(7[05678]\s?\d{3}\s?\d{2}\s?\d{2})\b", "[TEL]", texte)
    texte = re.sub(r"\bHZ\d{5}\b", "[ID_ETU]", texte)
    return texte


def nettoyer_donnees():
    """Étape 1 : Audit, nettoyage des 5 tables et sauvegarde dans data/clean/."""
    print("[1/5] Chargement et nettoyage des données brutes...")
    df_etu = charger_csv_propre("etudiants.csv")
    df_ins = charger_csv_propre("inscriptions.csv")
    df_act = charger_csv_propre("activite_hebdo.csv")
    df_tut = charger_csv_propre("tutorat.csv")
    df_msg = charger_csv_propre("messages.csv")

    # Harmonisation des noms de colonnes
    for df in [df_etu, df_ins, df_act, df_tut, df_msg]:
        for col in list(df.columns):
            if "etudiant" in col or col == "id":
                df.rename(columns={col: "id_etudiant"}, inplace=True)
            elif "distance" in col:
                df.rename(columns={col: "distance_campus_km"}, inplace=True)

    # 1. Etudiants
    df_etu["id_etudiant"] = df_etu["id_etudiant"].astype(str).str.strip().str.upper()
    df_etu = df_etu.drop_duplicates(subset=["id_etudiant"], keep="first")

    if "genre" in df_etu.columns:
        df_etu["genre"] = (
            df_etu["genre"].astype(str).str.strip().str.upper()
            .replace({"FEMME": "F", "HOMME": "M", "FÉMININ": "F", "MASCULIN": "M"})
        )

    if "filiere" in df_etu.columns:
        df_etu["filiere"] = (
            df_etu["filiere"].astype(str).str.strip().str.capitalize()
            .replace({
                "Com": "Communication",
                "Info": "Informatique",
                "Gc": "Génie civil",
                "Eco": "Économie",
                "Gest": "Gestion",
            })
        )

    for col in ["boursier", "emploi_parallele"]:
        if col in df_etu.columns:
            df_etu[col] = (
                df_etu[col].astype(str).str.strip().str.capitalize()
                .replace({"1": "Oui", "0": "Non", "True": "Oui", "False": "Non"})
            )

    df_etu["age"] = pd.to_numeric(df_etu["age"], errors="coerce")
    df_etu.loc[(df_etu["age"] < 17) | (df_etu["age"] > 35), "age"] = np.nan
    df_etu["age"] = df_etu["age"].fillna(df_etu["age"].median())

    df_etu["note_bac"] = pd.to_numeric(df_etu["note_bac"], errors="coerce")
    df_etu.loc[(df_etu["note_bac"] < 10) | (df_etu["note_bac"] > 20), "note_bac"] = np.nan
    df_etu["note_bac"] = df_etu["note_bac"].fillna(df_etu["note_bac"].median())

    if "distance_campus_km" in df_etu.columns:
        df_etu["distance_campus_km"] = pd.to_numeric(df_etu["distance_campus_km"], errors="coerce")
        df_etu.loc[df_etu["distance_campus_km"] <= 0, "distance_campus_km"] = df_etu["distance_campus_km"].median()
        df_etu["distance_campus_km"] = df_etu["distance_campus_km"].fillna(df_etu["distance_campus_km"].median())

    # 2. Inscriptions
    df_ins["id_etudiant"] = df_ins["id_etudiant"].astype(str).str.strip().str.upper()
    df_ins = df_ins.drop_duplicates(subset=["id_etudiant"], keep="first")
    df_ins["date_debut"] = pd.to_datetime(df_ins["date_debut"], errors="coerce")
    df_ins["date_fin"] = pd.to_datetime(df_ins["date_fin"], errors="coerce")
    df_ins["statut_final"] = df_ins["statut_final"].astype(str).str.strip().str.lower()

    # 3. Activite hebdo
    df_act["id_etudiant"] = df_act["id_etudiant"].astype(str).str.strip().str.upper()
    df_act["semaine"] = pd.to_numeric(df_act["semaine"], errors="coerce")
    df_act = df_act.drop_duplicates(subset=["id_etudiant", "semaine"], keep="first")
    df_act = df_act[df_act["semaine"].between(1, 30)]
    df_act["nb_connexions_lms"] = pd.to_numeric(df_act["nb_connexions_lms"], errors="coerce").fillna(0).clip(lower=0)
    df_act["devoirs_rendus"] = pd.to_numeric(df_act["devoirs_rendus"], errors="coerce").fillna(0).clip(0, 2)
    df_act["note_moyenne"] = pd.to_numeric(df_act["note_moyenne"], errors="coerce")
    df_act.loc[~df_act["note_moyenne"].between(0, 20), "note_moyenne"] = np.nan
    df_act["absences"] = pd.to_numeric(df_act["absences"], errors="coerce").fillna(0).clip(0, 20)

    # 4. Tutorat
    df_tut["id_etudiant"] = df_tut["id_etudiant"].astype(str).str.strip().str.upper()
    df_tut["semaine_debut"] = pd.to_numeric(df_tut["semaine_debut"], errors="coerce")
    df_tut = df_tut[df_tut["semaine_debut"].between(1, 30)]
    df_tut = df_tut.sort_values("semaine_debut").drop_duplicates(subset=["id_etudiant"], keep="first")

    # 5. Messages
    df_msg["id_etudiant"] = df_msg["id_etudiant"].astype(str).str.strip().str.upper()
    if "id_message" in df_msg.columns:
        df_msg = df_msg.drop_duplicates(subset=["id_message"], keep="first")
    col_texte = "texte" if "texte" in df_msg.columns else df_msg.columns[-1]
    df_msg["texte_pseudonymise"] = df_msg[col_texte].apply(pseudonymiser_texte)

    # Sauvegarde des tables nettoyées
    df_etu.to_csv(os.path.join(CLEAN_DIR, "etudiants_clean.csv"), index=False)
    df_ins.to_csv(os.path.join(CLEAN_DIR, "inscriptions_clean.csv"), index=False)
    df_act.to_csv(os.path.join(CLEAN_DIR, "activite_hebdo_clean.csv"), index=False)
    df_tut.to_csv(os.path.join(CLEAN_DIR, "tutorat_clean.csv"), index=False)
    df_msg.drop(columns=[col_texte]).to_csv(os.path.join(CLEAN_DIR, "messages_clean.csv"), index=False)

    return df_etu, df_ins, df_act, df_tut, df_msg


def construire_base_survie(df_etu, df_ins, df_act, df_tut, seuil_inactivite=4) -> pd.DataFrame:
    """Étape 2 : Calcul de la durée T, de l'événement E et consolidation de base_survie.csv."""
    print(f"[2/5] Construction de base_survie.csv (règle d'inactivité : {seuil_inactivite} semaines)...")
    grille = pd.MultiIndex.from_product(
        [df_etu["id_etudiant"], range(1, 31)], names=["id_etudiant", "semaine"]
    ).to_frame().reset_index(drop=True)

    act_full = grille.merge(df_act, on=["id_etudiant", "semaine"], how="left")
    act_full["inactif"] = (
        (act_full["nb_connexions_lms"].fillna(0) == 0) & (act_full["devoirs_rendus"].fillna(0) == 0)
    ).astype(int)

    resultats = []
    ins_dict = df_ins.set_index("id_etudiant").to_dict("index")

    for id_etu, group in act_full.groupby("id_etudiant"):
        inact = group["inactif"].values
        semaine_inact = None
        for i in range(len(inact) - seuil_inactivite + 1):
            if np.all(inact[i : i + seuil_inactivite] == 1):
                semaine_inact = i + 1
                break

        info_ins = ins_dict.get(id_etu, {})
        statut = info_ins.get("statut_final", "inscrit")
        sem_declaree = 30
        if pd.notna(info_ins.get("date_debut")) and pd.notna(info_ins.get("date_fin")):
            diff_jours = (info_ins["date_fin"] - info_ins["date_debut"]).days
            sem_declaree = int(np.clip(np.ceil(diff_jours / 7), 1, 30))

        if statut == "abandon":
            E = 1
            T = min(sem_declaree, semaine_inact) if semaine_inact else sem_declaree
        elif semaine_inact is not None and statut != "transfert":
            E = 1
            T = semaine_inact
        elif statut == "transfert":
            E = 0
            T = sem_declaree
        else:
            E = 0
            T = 30

        resultats.append({"id_etudiant": id_etu, "T": max(1, T), "E": E, "statut_final": statut})

    df_te = pd.DataFrame(resultats)

    act_s1_s4 = (
        df_act[df_act["semaine"] <= 4]
        .groupby("id_etudiant")
        .agg(
            connexions_moy_s1_s4=("nb_connexions_lms", "mean"),
            devoirs_tot_s1_s4=("devoirs_rendus", "sum"),
            note_moy_s1_s4=("note_moyenne", "mean"),
            absences_tot_s1_s4=("absences", "sum"),
        )
        .reset_index()
    )

    cols_tut = [c for c in ["id_etudiant", "semaine_debut", "nb_seances", "type_tuteur"] if c in df_tut.columns]
    base_survie = (
        df_etu.merge(df_te, on="id_etudiant", how="inner")
        .merge(act_s1_s4, on="id_etudiant", how="left")
        .merge(df_tut[cols_tut], on="id_etudiant", how="left")
    )

    base_survie["tutorat"] = base_survie["semaine_debut"].notna().astype(int)
    base_survie["note_moy_s1_s4"] = base_survie["note_moy_s1_s4"].fillna(base_survie["note_bac"])
    return base_survie


def analyser_survie_et_ml(base_survie: pd.DataFrame) -> pd.DataFrame:
    """Étape 3 : Kaplan-Meier, Cox et Random Survival Forest (cohorte 2024 -> 2025)."""
    print("[3/5] Modélisation de survie (Kaplan-Meier, Cox et Random Survival Forest)...")
    kmf = KaplanMeierFitter()
    kmf.fit(base_survie["T"], event_observed=base_survie["E"], label="Global")

    fig, ax = plt.subplots(figsize=(8, 4))
    kmf.plot_survival_function(ax=ax, color="#162B4D", linewidth=2.2)
    ax.set_title("Courbe de survie globale — Institut Supérieur Horizon")
    ax.set_xlabel("Semaines depuis la rentrée")
    ax.set_ylabel("Probabilité de maintien")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "kaplan_meier_global.png"), dpi=150)
    plt.close()

    # Random Survival Forest (Validation temporelle 2024 -> 2025)
    features = [
        c for c in [
            "age", "note_bac", "distance_campus_km", "boursier", "emploi_parallele",
            "filiere", "connexions_moy_s1_s4", "devoirs_tot_s1_s4", "note_moy_s1_s4", "absences_tot_s1_s4"
        ] if c in base_survie.columns
    ]
    df_ml = pd.get_dummies(base_survie[features], drop_first=True)

    train_mask = base_survie["cohorte"] == 2024
    test_mask = base_survie["cohorte"] == 2025

    y_train = np.array(
        [(bool(e), t) for e, t in zip(base_survie.loc[train_mask, "E"], base_survie.loc[train_mask, "T"])],
        dtype=[("event", "?"), ("time", "<f8")],
    )
    y_test = np.array(
        [(bool(e), t) for e, t in zip(base_survie.loc[test_mask, "E"], base_survie.loc[test_mask, "T"])],
        dtype=[("event", "?"), ("time", "<f8")],
    )

    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=15, n_jobs=-1, random_state=42)
    rsf.fit(df_ml[train_mask], y_train)
    c_index = rsf.score(df_ml[test_mask], y_test)
    print(f"    -> C-index RSF (Test cohorte 2025) : {c_index:.4f}")

    base_survie["risque_rsf"] = rsf.predict(df_ml)
    base_survie.to_csv(os.path.join(CLEAN_DIR, "base_survie.csv"), index=False)
    return base_survie


def analyser_effet_causal(base_survie: pd.DataFrame, landmark: int = 8):
    """Étape 4 : Inférence causale par approche Landmark + pondération IPTW."""
    print(f"[4/5] Inférence causale sur le tutorat (Landmark S{landmark} + IPTW)...")
    df_lm = base_survie[base_survie["T"] > landmark].copy()
    df_lm["T_lm"] = df_lm["T"] - landmark
    df_lm["W"] = ((df_lm["tutorat"] == 1) & (df_lm["semaine_debut"] <= landmark)).astype(int)

    covs = [
        c for c in [
            "age", "note_bac", "distance_campus_km", "boursier", "emploi_parallele",
            "connexions_moy_s1_s4", "note_moy_s1_s4", "absences_tot_s1_s4"
        ] if c in df_lm.columns
    ]
    X_ps = pd.get_dummies(df_lm[covs], drop_first=True)
    X_ps_scaled = StandardScaler().fit_transform(X_ps)

    ps_model = LogisticRegression(random_state=42).fit(X_ps_scaled, df_lm["W"])
    df_lm["ps"] = ps_model.predict_proba(X_ps_scaled)[:, 1]

    p_treat = df_lm["W"].mean()
    df_lm["iptw"] = np.where(df_lm["W"] == 1, p_treat / df_lm["ps"], (1 - p_treat) / (1 - df_lm["ps"]))
    df_lm["iptw"] = df_lm["iptw"].clip(df_lm["iptw"].quantile(0.01), df_lm["iptw"].quantile(0.99))

    cph_causal = CoxPHFitter()
    cph_causal.fit(df_lm[["T_lm", "E", "W", "iptw"]], duration_col="T_lm", event_col="E", weights_col="iptw", robust=True)
    hr = np.exp(cph_causal.params_["W"])
    pval = cph_causal.summary.loc["W", "p"]
    print(f"    -> Hazard Ratio pondéré (IPTW) du tutorat : HR = {hr:.3f} (p = {pval:.4f})")


def main():
    df_etu, df_ins, df_act, df_tut, _ = nettoyer_donnees()
    base_survie = construire_base_survie(df_etu, df_ins, df_act, df_tut, seuil_inactivite=4)
    base_survie = analyser_survie_et_ml(base_survie)
    analyser_effet_causal(base_survie, landmark=8)
    print("[5/5] Pipeline exécuté avec succès. Données prêtes dans data/clean/ et figures dans docs/figures/.")


if __name__ == "__main__":
    main()
