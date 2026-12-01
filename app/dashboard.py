import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Institut Supérieur Horizon — Suivi & Tutorat", layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #F4F6F9;
    }
    .horizon-header {
        background: linear-gradient(135deg, #162B4D 0%, #2B4570 60%, #E86F52 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(22, 43, 77, 0.15);
    }
    .horizon-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 26px;
    }
    .horizon-header p {
        color: #FDB462;
        margin: 6px 0 0 0;
        font-size: 15px;
        font-weight: 500;
    }
    .alerte-box {
        background-color: #FFFFFF;
        border-left: 6px solid #F37252;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        color: #162B4D;
    }
    div[data-testid="stMetricValue"] {
        color: #162B4D;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="horizon-header">
    <h1>Institut Supérieur Horizon — Pilotage du Décrochage & Tutorat</h1>
    <p>Plateforme d'aide à la décision pédagogique · Analyse de survie & Inférence causale</p>
</div>
""", unsafe_allow_html=True)

PROC_DIR = "data/clean" if os.path.exists("data/clean") else "data/processed"
df = pd.read_csv(os.path.join(PROC_DIR, "base_survie.csv"))
df_msg = pd.read_csv(os.path.join(PROC_DIR, "messages_clean.csv"))

# Harmonisation des filières pour supprimer tous les doublons
if "filiere" in df.columns:
    df["filiere"] = (
        df["filiere"].astype(str).str.strip().str.lower()
        .replace({
            "com": "Communication",
            "communication": "Communication",
            "droit": "Droit",
            "info": "Informatique",
            "informatique": "Informatique",
            "gc": "Génie civil",
            "genie civil": "Génie civil",
            "génie civil": "Génie civil",
            "eco": "Économie",
            "economie": "Économie",
            "économie": "Économie",
            "gest": "Gestion",
            "gestion": "Gestion",
        })
        .str.capitalize()
    )

# Modèle de Cox pour la courbe de survie individuelle (Exigence F7)
cols_cox = [c for c in ["T", "E", "age", "note_bac", "distance_campus_km", "boursier", "emploi_parallele", "connexions_moy_s1_s4", "absences_tot_s1_s4"] if c in df.columns]
df_cox = pd.get_dummies(df[cols_cox], drop_first=True)
cph = CoxPHFitter()
cph.fit(df_cox, duration_col="T", event_col="E")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Étudiants suivis", f"{len(df):,}".replace(",", " "))
col2.metric("Taux de décrochage global", f"{df['E'].mean():.1%}")
col3.metric("Étudiants en tutorat", f"{df['tutorat'].sum():,}".replace(",", " "))
col4.metric("Inscrits actifs à risque élevé", f"{len(df[(df['E'] == 0) & (df['risque_rsf'] > df['risque_rsf'].quantile(0.8))])}")

st.markdown("---")

onglet1, onglet2, onglet3 = st.tabs([
    "Étudiants à risque, Courbe individuelle & Fiche LLM",
    "Courbes de survie (Kaplan-Meier)",
    "Effet causal du tutorat"
])

with onglet1:
    st.subheader("Classement des étudiants encore inscrits les plus exposés")
    
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filieres_dispo = ["Toutes les filières"] + sorted(df["filiere"].dropna().unique().tolist())
        filiere_choisie = st.selectbox("Filtrer par filière :", filieres_dispo, key="select_filiere_top")
    with col_f2:
        nb_top = st.slider("Nombre d'étudiants affichés (Top N) :", min_value=5, max_value=50, value=20, step=5, key="slider_top_n")

    df_actifs = df[df["E"] == 0].copy()
    if filiere_choisie != "Toutes les filières":
        df_actifs = df_actifs[df_actifs["filiere"] == filiere_choisie]

    a_risque = df_actifs.sort_values("risque_rsf", ascending=False).head(nb_top)
    st.dataframe(
        a_risque[["id_etudiant", "filiere", "boursier", "connexions_moy_s1_s4", "absences_tot_s1_s4", "risque_rsf", "tutorat"]],
        use_container_width=True
    )

    id_choisi = st.selectbox("Sélectionner un étudiant pour générer sa fiche d'alerte et sa courbe individuelle :", a_risque["id_etudiant"], key="select_id_etu")
    etu = a_risque[a_risque["id_etudiant"] == id_choisi].squeeze()
    idx_etu = df[df["id_etudiant"] == id_choisi].index[0]
    msgs = df_msg[df_msg["id_etudiant"] == id_choisi]["texte_pseudonymise"].dropna().tolist()
    msgs_str = " | ".join(msgs) if msgs else "Aucun message récent signalé."

    col_fiche, col_courbe = st.columns([1.2, 1])

    with col_fiche:
        st.markdown(f"""
        <div class="alerte-box">
            <h4 style="color:#E85D44; margin-top:0;">Fiche d'alerte pédagogique — Étudiant {id_choisi}</h4>
            <ul>
                <li><b>Profil :</b> Filière <b>{etu['filiere']}</b> | Boursier : <b>{etu['boursier']}</b> | Emploi parallèle : <b>{etu['emploi_parallele']}</b></li>
                <li><b>Signaux précoces (S1–S4) :</b> {etu['connexions_moy_s1_s4']:.1f} connexions/semaine, {etu['devoirs_tot_s1_s4']} devoirs rendus, {etu['absences_tot_s1_s4']} absences.</li>
                <li><b>Score de risque (Modèle RSF) :</b> <span style="color:#E85D44; font-weight:bold;">{etu['risque_rsf']:.1f}</span></li>
                <li><b>Extraits de messages (pseudonymisés) :</b> <i>« {msgs_str} »</i></li>
            </ul>
            <p style="margin-bottom:0; color:#162B4D;"><b>Action recommandée :</b> Contacter l'étudiant pour un entretien bienveillant et proposer une entrée rapide en tutorat (avant la semaine 8).</p>
        </div>
        """, unsafe_allow_html=True)

    with col_courbe:
        fig_ind, ax_ind = plt.subplots(figsize=(6, 3.6))
        fig_ind.patch.set_facecolor("#F4F6F9")
        ax_ind.set_facecolor("#FFFFFF")
        surv_ind = cph.predict_survival_function(df_cox.loc[[idx_etu]])
        ax_ind.plot(surv_ind.index, surv_ind.values, color="#F37252", linewidth=2.5, label=f"Étudiant {id_choisi}")
        ax_ind.axhline(0.5, color="#8B9BB4", linestyle=":", label="Seuil critique (50 %)")
        ax_ind.set_title(f"Courbe de survie individuelle — {id_choisi}", color="#162B4D", fontsize=11)
        ax_ind.set_xlabel("Semaines depuis la rentrée", color="#162B4D")
        ax_ind.set_ylabel("Probabilité de maintien", color="#162B4D")
        ax_ind.set_ylim(0, 1.05)
        ax_ind.legend()
        ax_ind.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig_ind)


with onglet2:
    st.subheader("Probabilité de maintien dans le cursus sur 30 semaines")
    filtre = st.selectbox("Comparer les courbes par sous-groupe :", ["Global", "boursier", "emploi_parallele", "filiere"], key="select_sous_groupe_km")
    
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#F4F6F9")
    ax.set_facecolor("#FFFFFF")
    palette_horizon = ["#162B4D", "#F37252", "#FDB462", "#4A6FA5", "#8B9BB4"]
    
    kmf = KaplanMeierFitter()
    if filtre == "Global":
        kmf.fit(df["T"].astype(float), df["E"].astype(int), label="Ensemble des étudiants")
        kmf.plot_survival_function(ax=ax, color="#162B4D", linewidth=2.5)
    else:
        valeurs_valides = df[filtre].dropna().unique()
        for i, val in enumerate(valeurs_valides):
            m = df[filtre] == val
            if m.sum() > 0:
                kmf.fit(df.loc[m, "T"].astype(float), df.loc[m, "E"].astype(int), label=f"{filtre} = {val}")
                kmf.plot_survival_function(ax=ax, color=palette_horizon[i % len(palette_horizon)], linewidth=2)
            
    ax.set_xlabel("Semaines depuis la rentrée", color="#162B4D")
    ax.set_ylabel("Probabilité de rester inscrit", color="#162B4D")
    ax.grid(True, linestyle="--", alpha=0.3)
    st.pyplot(fig)
    st.subheader("Taux de décrochage par filière (du plus élevé au plus faible)")
    stats_filiere = (
        df.groupby("filiere")
        .agg(
            Effectif=("id_etudiant", "count"),
            Abandons=("E", "sum"),
            Taux_decrochage=("E", lambda x: f"{x.mean():.1%}")
        )
        .sort_values("Abandons", ascending=False)
        .reset_index()
    )
    st.dataframe(stats_filiere, use_container_width=True)


with onglet3:
    st.subheader("Évaluation causale du programme de tutorat (Landmark S8 + IPTW)")
    
    LANDMARK = 8
    df_lm = df[df["T"] > LANDMARK].copy()
    df_lm["T_lm"] = df_lm["T"] - LANDMARK
    df_lm["W"] = ((df_lm["tutorat"] == 1) & (df_lm["semaine_debut"] <= LANDMARK)).astype(int)

    covs = [c for c in ["age", "note_bac", "distance_campus_km", "boursier", "emploi_parallele", "connexions_moy_s1_s4", "note_moy_s1_s4", "absences_tot_s1_s4"] if c in df_lm.columns]
    X_ps = pd.get_dummies(df_lm[covs], drop_first=True)
    X_ps_scaled = StandardScaler().fit_transform(X_ps)

    ps_model = LogisticRegression(random_state=42).fit(X_ps_scaled, df_lm["W"])
    df_lm["ps"] = ps_model.predict_proba(X_ps_scaled)[:, 1]

    p_treat = df_lm["W"].mean()
    df_lm["iptw"] = np.where(df_lm["W"] == 1, p_treat / df_lm["ps"], (1 - p_treat) / (1 - df_lm["ps"]))
    df_lm["iptw"] = df_lm["iptw"].clip(df_lm["iptw"].quantile(0.01), df_lm["iptw"].quantile(0.99))

    cph_causal = CoxPHFitter()
    cph_causal.fit(df_lm[["T_lm", "E", "W", "iptw"]], duration_col="T_lm", event_col="E", weights_col="iptw", robust=True)
    hr_causal = np.exp(cph_causal.params_["W"])
    baisse_risque = (1 - hr_causal) * 100

    st.markdown(f"""
    <div class="alerte-box" style="border-left-color: #162B4D; margin-bottom: 20px;">
        <h4 style="color:#162B4D; margin-top:0;">Verdict causal après neutralisation des biais (Landmark S8 + IPTW)</h4>
        <p>Une fois éliminés le <b>biais de sélection</b> et le <b>biais du temps immortel</b>, le tutorat affiche un <b>Hazard Ratio pondéré de {hr_causal:.2f}</b>, soit une réduction relative du risque de décrochage de <b>{baisse_risque:.1f} %</b> chez les étudiants accompagnés avant la semaine 8.</p>
    </div>
    """, unsafe_allow_html=True)

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        fig_km_w, ax_km_w = plt.subplots(figsize=(6, 4))
        fig_km_w.patch.set_facecolor("#F4F6F9")
        ax_km_w.set_facecolor("#FFFFFF")
        kmf_w = KaplanMeierFitter()
        for val, label, col_c in [(1, "Tutorés (avant S8)", "#162B4D"), (0, "Non tutorés", "#F37252")]:
            m = df_lm["W"] == val
            kmf_w.fit(df_lm.loc[m, "T_lm"], df_lm.loc[m, "E"], weights=df_lm.loc[m, "iptw"], label=label)
            kmf_w.plot_survival_function(ax=ax_km_w, color=col_c, linewidth=2.3)
        ax_km_w.set_title("Survie pondérée IPTW (à partir de la semaine 8)", color="#162B4D", fontsize=11)
        ax_km_w.set_xlabel("Semaines écoulées après S8", color="#162B4D")
        ax_km_w.set_ylabel("Probabilité de maintien", color="#162B4D")
        ax_km_w.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig_km_w)

    with col_g2:
        def calc_smd(d, c, w_col=None):
            t, ctrl = d[d["W"] == 1], d[d["W"] == 0]
            if w_col is None:
                m1, m0, v1, v0 = t[c].mean(), ctrl[c].mean(), t[c].var(), ctrl[c].var()
            else:
                m1, m0 = np.average(t[c], weights=t[w_col]), np.average(ctrl[c], weights=ctrl[w_col])
                v1 = np.average((t[c] - m1)**2, weights=t[w_col])
                v0 = np.average((ctrl[c] - m0)**2, weights=ctrl[w_col])
            return abs(m1 - m0) / np.sqrt((v1 + v0) / 2)

        X_tmp = X_ps.copy()
        X_tmp["W"], X_tmp["iptw"] = df_lm["W"].values, df_lm["iptw"].values
        smds = [{"var": c, "avant": calc_smd(X_tmp, c), "apres": calc_smd(X_tmp, c, "iptw")} for c in X_ps.columns]
        df_smd = pd.DataFrame(smds).sort_values("avant")

        fig_lp, ax_lp = plt.subplots(figsize=(6, 4))
        fig_lp.patch.set_facecolor("#F4F6F9")
        ax_lp.set_facecolor("#FFFFFF")
        ax_lp.scatter(df_smd["avant"], df_smd["var"], color="#8B9BB4", label="Avant pondération", s=50)
        ax_lp.scatter(df_smd["apres"], df_smd["var"], color="#F37252", label="Après IPTW", s=60)
        ax_lp.axvline(0.1, color="#162B4D", linestyle="--", label="Seuil cible (0,10)")
        ax_lp.set_title("Équilibre des covariables (Love Plot)", color="#162B4D", fontsize=11)
        ax_lp.set_xlabel("Différence standardisée moyenne (SMD)", color="#162B4D")
        ax_lp.legend(fontsize=8)
        ax_lp.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig_lp)
