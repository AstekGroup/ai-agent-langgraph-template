# LangGraph - Guide des Types d'Agents

**Date de mise à jour : Novembre 2025**

Ce document décrit les types d'agents disponibles dans les templates LangGraph de ce repository. Ces patterns sont implémentés de manière cohérente pour permettre une comparaison et une réutilisation facilitées.

## Vue d'ensemble

Ce repository contient des templates pour six types d'agents fondamentaux, chacun résolvant différents besoins d'orchestration et de complexité. Ces patterns sont implémentés avec LangGraph (LangChain).

## Types d'Agents Disponibles

Les mêmes types d'agents que documentés dans le repository central sont disponibles ici :

- **Simple Agent** ⭐ (Débutant)
- **Sequential Agent** ⭐⭐ (Intermédiaire)
- **Parallel Agent** ⭐⭐ (Intermédiaire)
- **Loop Agent** ⭐⭐⭐ (Avancé)
- **RAG Agent** ⭐⭐ (Intermédiaire)
- **Custom Agent** ⭐⭐⭐ (Avancé)

> **Note** : Pour une documentation détaillée de chaque type d'agent, consultez le fichier [Agents.md](../Agents.md) du repository central.

## Implémentation LangGraph

### Caractéristiques LangGraph

- **Graphes d'état** : Contrôle précis sur les workflows d'agents
- **Streaming** : Support natif pour le streaming de réponses
- **Multi-agents** : Systèmes multi-agents complexes
- **Persistance** : Sauvegarde et restauration d'état
- **Checkpointing** : Reprise après interruption

### Templates Disponibles

Les templates seront ajoutés progressivement. Consultez le répertoire `templates/python/` pour voir les templates disponibles.

## Structure Standardisée

Chaque template dans ce repository suit une structure standardisée :

```
template-name/
├── README.md               # Documentation du template
├── env.example             # Variables d'environnement
├── src/                    # Code source
│   └── agent_name/
│       ├── __init__.py
│       ├── agent.py        # Agent principal
│       ├── tools.py        # Outils (si applicable)
│       └── sub_agents.py  # Sous-agents (si applicable)
├── tests/                  # Tests unitaires
├── deployment/             # Scripts de déploiement
└── docs/                   # Documentation additionnelle
```

## Best Practices LangGraph

### 1. Utilisation des graphes d'état

- Définir clairement les états de votre graphe
- Utiliser les nœuds pour encapsuler la logique
- Implémenter des conditions de transition claires

### 2. Gestion d'état

- Utiliser les checkpoints pour la persistance
- Préfixer les artefacts utilisateur avec `user:`
- Gérer l'état de manière appropriée

### 3. Streaming

- Utiliser le streaming pour améliorer l'expérience utilisateur
- Gérer les callbacks pour le streaming

### 4. Performance

- Utiliser le parallélisme pour les tâches indépendantes
- Mettre en cache les résultats coûteux
- Limiter les itérations dans LoopAgent

### 5. Sécurité

- Valider les entrées utilisateur
- Sanitizer les réponses avant affichage
- Gérer les secrets via variables d'environnement

## Ressources

- [Documentation LangGraph](https://langchain-ai.github.io/langgraph/)
- [Documentation LangChain](https://python.langchain.com/)
- [Exemples LangGraph](https://github.com/langchain-ai/langgraph)

## Support

Pour toute question sur les patterns d'agents LangGraph :

- Consulter la documentation dans `resources/`
- Référencer les exemples dans les templates
- Ouvrir une issue dans le repository GitHub

