# LangGraph Template Repository

[![GitHub](https://img.shields.io/badge/GitHub-AstekGroup-blue)](https://github.com/AstekGroup/ai-agent-langgraph-template)
[![License](https://img.shields.io/badge/License-Educational-yellow)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)

**Date : Novembre 2025**

Ce repository contient des templates complets pour créer des agents LangGraph (LangChain) en Python, ainsi qu'une documentation exhaustive pour guider les développeurs et les IA.

**Dépôt GitHub :** [https://github.com/AstekGroup/ai-agent-langgraph-template](https://github.com/AstekGroup/ai-agent-langgraph-template)

## 📑 Table des matières

- [🚀 Démarrage rapide](#-démarrage-rapide)
- [📋 Prérequis](#-prérequis)
- [📁 Structure du repository](#-structure-du-repository)
- [💻 Utilisation rapide](#-utilisation-rapide)
- [🎯 Templates disponibles](#-templates-disponibles)
- [⚙️ Configuration](#️-configuration)
- [📚 Documentation](#-documentation)
- [🧪 Tests](#-tests)
- [📦 Installation des dépendances](#-installation-des-dépendances)
- [🤝 Contribution](#-contribution)
- [🔗 Ressources externes](#-ressources-externes)

## 🚀 Démarrage rapide

```bash
# Cloner le dépôt
git clone https://github.com/AstekGroup/ai-agent-langgraph-template.git
cd ai-agent-langgraph-template

# Ou via SSH
git clone git@github.com:AstekGroup/ai-agent-langgraph-template.git
```

## 📋 Prérequis

### Pour les templates Python

- **Python** : Version 3.10 ou supérieure
- **Gestionnaire de paquets** : Poetry ou uv (recommandé)
- **LangChain** : Version 0.1.0 ou supérieure
- **LangGraph** : Version 0.1.0 ou supérieure
- **Compte OpenAI/Anthropic** : Pour utiliser les modèles LLM (selon configuration)

## 📁 Structure du repository

```
ai-agent-langgraph-template/
├── README.md                          # Ce fichier - Vue d'ensemble
├── Agents.md                          # Guide spécifique pour les IA assistants
├── resources/                          # Documentation approfondie
│   ├── README.md                      # Index des ressources
│   └── ...                            # Guides détaillés
└── templates/                          # Templates d'agents
    ├── docs/                          # Documentation des templates
    │   ├── README.md                  # Guide de création de templates
    │   └── CREATION_GUIDE.md          # Guide de création détaillé
    └── python/                        # Templates Python
        ├── README.md                  # Guide des templates Python
        ├── simple-agent/              # Template Simple Agent
        ├── sequential-agent/          # Template Sequential Agent
        ├── parallel-agent/            # Template Parallel Agent
        ├── loop-agent/                # Template Loop Agent
        ├── rag-agent/                 # Template RAG Agent
        └── custom-agent/              # Template Custom Agent
```

## 🎯 Templates disponibles

Les templates suivants sont disponibles ou en cours de développement :

- 🔄 **Simple Agent** : Agent de base avec un ou plusieurs outils *(à venir)*
- 🔄 **Sequential Agent** : Pipeline séquentiel d'agents *(à venir)*
- 🔄 **Parallel Agent** : Agents exécutés en parallèle *(à venir)*
- 🔄 **Loop Agent** : Boucle d'amélioration itérative *(à venir)*
- 🔄 **RAG Agent** : Agent avec Retrieval-Augmented Generation *(à venir)*
- 🔄 **Custom Agent** : Logique personnalisée avec orchestration spécifique *(à venir)*

> **Note** : Les templates seront ajoutés progressivement. Consultez [Agents.md](Agents.md) pour comprendre les patterns génériques.

## ⚙️ Configuration

La configuration se fait via des variables d'environnement. Consultez les fichiers `env.example` dans chaque template pour plus de détails.

## 📚 Documentation

### Documentation Générique

- **[Agents.md](Agents.md)** : Guide spécifique LangGraph pour les IA assistants
- **[resources/](resources/)** : Documentation approfondie du framework

### Documentation par Template

Chaque template contient sa propre documentation dans son répertoire, incluant :
- Un fichier `README.md` avec les instructions d'utilisation
- Un fichier `env.example` pour la configuration
- Des exemples de code et de workflows

## 🧪 Tests

Chaque template inclut des tests unitaires. Consultez la documentation spécifique de chaque template pour plus de détails.

## 📦 Installation des dépendances

Les instructions d'installation sont spécifiques à chaque template. Consultez le `README.md` de chaque template pour plus de détails.

## 🤝 Contribution

Les contributions sont les bienvenues ! Consultez la documentation dans `templates/docs/` pour comprendre comment créer de nouveaux templates.

## 🔗 Ressources externes

- [Documentation LangGraph](https://langchain-ai.github.io/langgraph/)
- [Documentation LangChain](https://python.langchain.com/)
- [Exemples LangGraph](https://github.com/langchain-ai/langgraph)

## 📝 Licence

Ce template est fourni à des fins éducatives et de développement.

## 🤝 Support

Pour toute question ou problème :
- Consulter [Agents.md](Agents.md) pour les patterns génériques
- Consulter la documentation spécifique dans `resources/`
- Ouvrir une issue dans le repository GitHub

