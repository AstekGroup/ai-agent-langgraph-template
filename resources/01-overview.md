# Vue d'ensemble - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Introduction

LangChain et LangGraph sont deux frameworks complémentaires pour construire des applications alimentées par des modèles de langage (LLM). Ils offrent des abstractions puissantes pour créer des agents intelligents, des chaînes de traitement complexes et des workflows avec état.

## LangChain

### Qu'est-ce que LangChain ?

LangChain est un framework open-source pour développer des applications alimentées par des modèles de langage (LLM). Il simplifie chaque étape du cycle de vie des applications LLM en offrant :

- **Composants modulaires** : Des abstractions standardisées pour les modèles, les prompts, les chaînes, les agents, et les outils
- **LangChain Expression Language (LCEL)** : Un langage déclaratif pour composer des workflows complexes
- **Intégrations** : Plus de 700 intégrations avec des outils, bases de données, et services externes
- **Agnostique du fournisseur** : Fonctionne avec OpenAI, Anthropic, Google, et bien d'autres

### Version 1.0 (Novembre 2025)

La version 1.0 de LangChain introduit :

- **API simplifiée** : La fonction `create_agent()` pour créer rapidement des agents
- **Middleware** : Système de middleware pour personnaliser le comportement des agents
- **Améliorations de performance** : Optimisations pour les opérations parallèles et le streaming
- **Meilleure intégration** : Support amélioré pour les types de contenu et les outils

### Cas d'utilisation

- **Applications RAG** : Retrieval-Augmented Generation pour des systèmes de questions-réponses
- **Agents autonomes** : Agents capables d'utiliser des outils et de prendre des décisions
- **Chaînes de traitement** : Pipelines de traitement de texte et de données
- **Applications conversationnelles** : Chatbots et assistants avec mémoire contextuelle

## LangGraph

### Qu'est-ce que LangGraph ?

LangGraph est un framework d'orchestration bas niveau pour construire, gérer et déployer des agents à long terme avec état. Il offre :

- **Graphes d'état** : Contrôle précis sur les workflows d'agents via des graphes d'état
- **Exécution durable** : Persistance de l'état et reprise après interruption
- **Human-in-the-loop** : Intégration humaine dans la boucle d'exécution
- **Mémoire complète** : Gestion avancée de la mémoire conversationnelle
- **Streaming natif** : Support natif pour le streaming de réponses

### Caractéristiques principales

- **StateGraph** : Système de graphes avec état pour orchestrer des workflows complexes
- **Checkpointing** : Sauvegarde et restauration d'état pour des exécutions longues
- **Multi-agents** : Support pour des systèmes multi-agents avec supervision
- **Persistence** : Stockage d'état dans PostgreSQL, Redis, ou en mémoire

### Cas d'utilisation

- **Agents à long terme** : Agents qui maintiennent leur état sur plusieurs interactions
- **Workflows complexes** : Systèmes nécessitant un contrôle précis du flux d'exécution
- **Systèmes multi-agents** : Orchestration de plusieurs agents travaillant ensemble
- **Applications avec état** : Applications nécessitant une gestion d'état sophistiquée

## Relation entre LangChain et LangGraph

LangGraph et LangChain sont complémentaires :

- **LangChain** fournit les composants de haut niveau (modèles, prompts, outils)
- **LangGraph** utilise LangChain comme runtime pour exécuter les agents
- **LangGraph** ajoute l'orchestration avec état et la persistance
- Ensemble, ils forment une suite complète pour construire des agents intelligents

## Prérequis

- **Python** : Version 3.10 ou supérieure
- **Gestionnaire de paquets** : pip, Poetry, ou uv (recommandé)
- **Compte LLM** : OpenAI, Anthropic, ou autre fournisseur selon vos besoins

## Installation

```bash
# Installation de LangChain
pip install --upgrade langchain

# Installation de LangGraph
pip install --upgrade langgraph

# Installation avec uv (recommandé)
uv pip install langchain langgraph
```

## Prochaines étapes

- [Architecture détaillée](02-architecture.md)
- [Guide de démarrage rapide](03-getting-started.md)
- [Référence API](04-api-reference.md)
- [Exemples et patterns](05-examples-patterns.md)

