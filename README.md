# Institut Supérieur Horizon — Anticipation du décrochage et effet causal du tutorat

Projet individuel de Data Science et IA générative (Filière Expert IA & LLM).  
**Dépôt GitHub :** `horizon-decrochage-tutorat`

---

## 1. Contexte et objectifs
L'Institut Supérieur Horizon souhaite réduire l'abandon en cours d'année en répondant à deux questions opérationnelles :
1. **Question prédictive (Analyse de survie & ML) :** À quel moment du cursus (sur 30 semaines) le risque de décrochage est-il le plus élevé et quels sont les profils les plus exposés ?
2. **Question causale (Inférence causale) :** Le programme de tutorat réduit-il réellement le décrochage une fois neutralisés le biais de sélection et le biais du temps immortel ?

---

## 2. Architecture du dépôt

```text
horizon-decrochage-tutorat/
├── README.md                        # Présentation, installation et reproductibilité
├── requirements.txt                 # Dépendances Python avec versions exactes
├── data/
│   ├── raw/                         # Les 5 fichiers CSV bruts (non modifiés)
│   └── clean/                       # Les 5 tables nettoyées + la table d'analyse base_survie.csv
├── src/
│   └── pipeline.py                  # Script principal exécutant l'ensemble du pipeline de bout en bout
├── notebooks/
│   └── 01_analyse_complete.ipynb    # Notebook exploratoire complet : nettoyage, EDA, survie, ML, causalité, LLM
├── tests/
│   └── test_qualite.py              # 6 tests automatiques de qualité des données (pytest)
├── app/
│   └── dashboard.py                 # Application locale Streamlit d'aide à la décision
└── docs/
    ├── journal_nettoyage.md         # Inventaire des anomalies détectées, traitements et bilan avant/après
    ├── rapport_technique.pdf        # Rapport détaillé (méthodes, résultats, limites, éthique)
    ├── note_synthese.pdf            # Note exécutive de 2 pages pour la direction des études
    ├── dossier_gestion_projet.pdf   # Suivi Scrum, Kanban, burndown charts et bilan personnel
    ├── support_soutenance.pdf       # Support de présentation orale (15 minutes)
    └── demo_dashboard.mp4           # Vidéo de démonstration de l'application (3 minutes)
```

---

## 3. Installation et reproductibilité

### Installation de l'environnement
```bash
conda create -n horizon python=3.10 -y
conda activate horizon
pip install -r requirements.txt
```

### Commande unique pour relancer l'intégralité du pipeline
Depuis la racine du projet, exécuter le script principal (génération des données propres dans `data/clean/`, entraînement des modèles de survie, estimations causales et export des figures dans `docs/figures/`) :
```bash
python src/pipeline.py
```

### Exécution des tests automatiques de qualité
```bash
pytest
```

### Lancement du tableau de bord local (Streamlit)
```bash
streamlit run app/dashboard.py
```

---

## 4. Livrables documentaires
* [Journal de nettoyage](docs/journal_nettoyage.md)
* [Rapport technique complet](docs/rapport_technique.pdf)
* [Note de synthèse pour la direction](docs/note_synthese.pdf)
* [Dossier de gestion de projet](docs/dossier_gestion_projet.pdf)

---

## 5. Éthique, protection des données et déclaration d'usage de l'IA
* **Protection des données :** Conformément à la **loi sénégalaise n° 2008-12 du 25 janvier 2008** portant sur la protection des données à caractère personnel (et aux principes du RGPD), tous les messages étudiants sont pseudonymisés (suppression des adresses e-mail, numéros de téléphone et identifiants nominatifs) avant tout traitement analytique ou génération par LLM. Le score de risque constitue strictement un outil d'aide à la décision humaine.
* **Déclaration d'usage d'assistants IA :** Un assistant IA (LLM) a été utilisé durant le développement pour structurer l'architecture du pipeline Python, optimiser les expressions régulières de pseudonymisation et vérifier la syntaxe des tests unitaires. L'ensemble du code, des choix méthodologiques (DAG, approche Landmark, pondération IPTW) et des interprétations a été vérifié et maîtrisé par l'auteur.

# okey tonton claude you eating 
