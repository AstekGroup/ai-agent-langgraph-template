# Templates Python LangGraph

Ce répertoire contient les templates Python pour créer des agents LangGraph.

## Templates Disponibles

Les templates suivants sont disponibles :

- ✅ **Simple Agent** : Agent de base avec un ou plusieurs outils
- ✅ **Sequential Agent** : Pipeline séquentiel d'agents
- ✅ **Parallel Agent** : Agents exécutés en parallèle
- ✅ **Loop Agent** : Boucle d'amélioration itérative
- ✅ **RAG Agent** : Agent avec Retrieval-Augmented Generation
- ✅ **Custom Agent** : Logique personnalisée avec orchestration spécifique

## Prérequis

- **Python** : Version 3.10 ou supérieure
- **Gestionnaire de paquets** : uv (recommandé) ou pip
- **LangChain** : Version 1.0.0 ou supérieure
- **LangGraph** : Version 1.0.0 ou supérieure

## Utilisation

1. Choisir un template dans la liste ci-dessus
2. Naviguer vers le répertoire du template
3. Suivre les instructions dans le `README.md` du template
4. Configurer les variables d'environnement via `env.example`

## Structure Standardisée

Chaque template suit cette structure :

```
template-name/
├── README.md               # Documentation du template
├── env.example             # Variables d'environnement
├── pyproject.toml          # Configuration du projet
├── run.py                  # Point d'entrée
├── src/                    # Code source
│   └── agent_name/
│       ├── __init__.py
│       ├── agent.py        # Agent principal
│       ├── tools.py        # Outils (si applicable)
│       └── sub_agents.py  # Sous-agents (si applicable)
├── tests/                  # Tests unitaires
└── deployment/             # Scripts de déploiement
```

## Documentation

Consultez le fichier `README.md` dans chaque template pour des instructions détaillées.

