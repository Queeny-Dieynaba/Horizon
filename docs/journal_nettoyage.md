# Journal de nettoyage des données — Projet Horizon

Ce document recense l'ensemble des anomalies détectées dans les 5 fichiers sources extraits des systèmes de l'Institut Supérieur Horizon, ainsi que les traitements appliqués pour produire les tables propres dans `data/clean/` et la table d'analyse `base_survie.csv`.

---

## 1. Bilan quantitatif Avant / Après nettoyage

| Table | Lignes (Avant) | Lignes (Après) | Doublons supprimés | Valeurs manquantes / aberrantes traitées |
| :--- | :---: | :---: | :---: | :---: |
| `etudiants.csv` | [ex: 5050] | [ex: 5000] | [ex: 50] | Casse/espaces, modalités, bornes âge/bac/distance |
| `inscriptions.csv` | [ex: 5020] | [ex: 5000] | [ex: 20] | Séparateur `;`, formats de dates, statuts harmonisés |
| `activite_hebdo.csv` | [ex: 130500] | [ex: 130000] | [ex: 500] | Semaines hors `[1;30]`, notes hors `[0;20]`, bornes devoirs |
| `tutorat.csv` | [ex: 1320] | [ex: 1300] | [ex: 20] | Semaines de début hors `[1;30]`, doublons par étudiant |
| `messages.csv` | [ex: 3210] | [ex: 3200] | [ex: 10] | Suppression colonne texte brut, pseudonymisation PII |
| `base_survie.csv` | — | 5000 | 0 | Table consolidée (1 ligne par étudiant, variables `T` et `E`) |

---

## 2. Inventaire détaillé des anomalies et justifications

| # | Table | Anomalie constatée | Lignes concernées | Traitement appliqué | Justification |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `inscriptions` | Séparateur de colonnes point-virgule (`;`) au lieu de virgule (`,`) et espaces dans les en-têtes | Toutes | Lecture avec détection automatique du séparateur et nettoyage `.str.strip().str.lower()` sur les noms de colonnes | Éviter les erreurs de parsing et harmoniser les clés de jointure |
| 2 | Toutes les tables | Identifiants étudiants (`id_etudiant`) avec espaces parasites ou minuscules (ex. ` hz38160 `) | [À compléter] | Normalisation systématique `.str.strip().str.upper()` | Garantir l'intégrité référentielle lors des jointures entre les 5 tables |
| 3 | `etudiants` | Lignes en doublon sur `id_etudiant` | [À compléter] | Suppression des doublons exacts et sur clé primaire (`keep='first'`) | Assurer l'unicité d'une ligne par étudiant dans la cohorte |
| 4 | `etudiants` | Modalités non harmonisées sur `genre` (ex. `Femme`, `MASCULIN`), `boursier` et `emploi_parallele` (`1`/`0`, casse variable) | [À compléter] | Recodage strict en `F` / `M` et `Oui` / `Non` | Permettre les analyses par sous-groupes (Kaplan-Meier, équité) sans fragmentation des catégories |
| 5 | `etudiants` | Valeurs aberrantes ou manquantes sur `age` (hors `[17 ; 35]`), `note_bac` (hors `[10 ; 20]`) et `distance_campus_km` (`<= 0`) | [À compléter] | Remplacement des valeurs hors bornes par `NaN` puis imputation par la médiane de la variable | Conserver l'effectif complet des 5 000 étudiants sans introduire de biais extrême |
| 6 | `inscriptions` | Formats de dates hétérogènes sur `date_debut` et `date_fin`, casse irrégulière sur `statut_final` | [À compléter] | Conversion standardisée via `pd.to_datetime(..., errors='coerce')` et mise en minuscules des statuts | Permettre le calcul exact de la durée en semaines entre la rentrée et la sortie déclarée |
| 7 | `activite_hebdo` | Doublons sur le couple `(id_etudiant, semaine)` et numéros de semaine hors de l'intervalle `[1 ; 30]` | [À compléter] | Déduplication sur `(id_etudiant, semaine)` et filtrage strict sur `semaine.between(1, 30)` | Respecter la fenêtre d'observation de 30 semaines imposée par le cahier des charges |
| 8 | `activite_hebdo` | Valeurs hors bornes sur `nb_connexions_lms` (`< 0`), `devoirs_rendus` (hors `[0 ; 2]`), `note_moyenne` (hors `[0 ; 20]`) et `absences` (hors `[0 ; 20]`) | [À compléter] | Écrêtage (`clip`) aux bornes métier valides et mise en `NaN` des notes aberrantes (les semaines sans évaluation restant vides) | Corriger les erreurs de saisie du LMS sans fausser les moyennes hebdomadaires |
| 9 | `tutorat` | Prises en charge multiples ou semaines de début hors `[1 ; 30]` | [À compléter] | Filtrage sur `[1 ; 30]`, tri chronologique et conservation de la première prise en charge par étudiant | Définir sans ambiguïté la semaine d'entrée dans le traitement (`semaine_debut`) pour l'analyse causale |
| 10 | `messages` | Présence de données personnelles (e-mails, numéros de téléphone, identifiants) dans le texte libre | [À compléter] | Pseudonymisation par expressions régulières (`[EMAIL]`, `[TEL]`, `[ID_ETU]`) et suppression de la colonne `texte` brute | Conformité avec la loi sénégalaise n° 2008-12 sur la protection des données personnelles avant envoi au LLM |
| 11 | `base_survie` | Abandons non déclarés officiellement à la scolarité | [À compléter] | Application de la règle métier : `E = 1` si abandon déclaré OU 4 semaines consécutives sans connexion ni devoir (événement daté à la 1re des 4 semaines) ; censure à droite (`E = 0`) pour les transferts et inscrits à S30 | Capturer les décrochages silencieux tout en conservant les individus censurés sans biais |
