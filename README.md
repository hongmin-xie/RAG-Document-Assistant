# RAG Document Assistant

Assistant IA de recherche et d'analyse documentaire basé sur une architecture RAG (Retrieval-Augmented Generation).

Ce projet permet d'interroger en langage naturel des rapports financiers publics de L'Oréal et de générer des réponses contextualisées accompagnées des sources documentaires retrouvées.

## Démonstration

![Interface RAG Document Assistant](screenshots/app_demo.png)

## Objectifs

- Automatiser la recherche d'informations dans des documents PDF.
- Mettre en place un pipeline de recherche sémantique.
- Intégrer un LLM via une API REST locale.
- Développer une interface conversationnelle interactive.

## Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement du pipeline |
| PyPDF | Extraction du texte |
| LangChain | Segmentation et recherche documentaire |
| Hugging Face | Modèle d'embedding multilingue |
| ChromaDB | Stockage et recherche vectorielle |
| Qwen3-0.6B | Génération de réponses |
| Ollama | API REST locale |
| Streamlit | Interface utilisateur |

## Architecture

```text
Documents PDF
      |
Extraction et nettoyage
      |
Chunking (LangChain)
      |
Embeddings (Hugging Face)
      |
ChromaDB
      |
Recherche sémantique
      |
Prompt + Contexte documentaire
      |
Qwen3 via Ollama
      |
Réponse + Sources
      |
Interface Streamlit
```

## Corpus documentaire

Le corpus initial repose sur le rapport des résultats annuels 2025 de L'Oréal.

| Indicateur | Valeur |
|---|---:|
| Documents | 1 |
| Pages | 20 |
| Caractères extraits | 54 109 |
| Chunks | 85 |
| Taille maximale des chunks | 800 caractères |
| Chevauchement | 120 caractères |
| Dimension des embeddings | 384 |
| Top-k | 5 |

## Structure du projet

```text
RAG-Document-Assistant/
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   └── rag.py
├── screenshots/
├── app.py
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## Installation

Prérequis : Python 3.12 et Ollama.

Créer un environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install -r requirements.txt
```

Télécharger le modèle Qwen3 :

```bash
ollama pull qwen3:0.6b
```

Télécharger le document PDF depuis la source officielle indiquée dans `data/README.md` et le placer dans le dossier `data/raw/`.

## Utilisation

Construire la base vectorielle :

```bash
python -m src.ingestion
```

Lancer l'application :

```bash
python -m streamlit run app.py
```

Accéder à l'interface : http://localhost:8501

## Exemples de questions

- Quel est le chiffre d'affaires de L'Oréal en 2025 ?
- Comment évoluent les ventes de L'Oréal en Chine ?
- Quelle division affiche la plus forte croissance ?
- Comment évolue la marge opérationnelle du groupe ?

## Limites et perspectives

Le modèle Qwen3-0.6B a été sélectionné pour permettre une exécution locale avec des ressources matérielles limitées.

Des erreurs d'interprétation et des hallucinations peuvent subsister, notamment lors du traitement des données financières. Les sources affichées correspondent aux passages retrouvés et ne garantissent pas l'exactitude des réponses.

La qualité de la recherche et des réponses n'a pas encore fait l'objet d'une évaluation quantitative systématique.

Les principales pistes d'amélioration concernent le filtrage du bruit documentaire, la qualité de l'extraction des tableaux financiers et l'évaluation du système RAG.

## Sources et droits d'utilisation

Les documents utilisés proviennent du site officiel L'Oréal Finance.

Les rapports originaux, les textes extraits et la base vectorielle ne sont pas redistribués dans ce dépôt.

Ce projet personnel est réalisé à des fins d'apprentissage et de démonstration technique. Il est indépendant du groupe L'Oréal.