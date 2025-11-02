# Templates Python LangGraph

Ce répertoire contient les templates Python pour créer des agents LangGraph.

## Templates Disponibles

Les templates suivants sont disponibles ou en cours de développement :

- 🔄 **Simple Agent** : Agent de base avec un ou plusieurs outils *(à venir)*
- 🔄 **Sequential Agent** : Pipeline séquentiel d'agents *(à venir)*
- 🔄 **Parallel Agent** : Agents exécutés en parallèle *(à venir)*
- 🔄 **Loop Agent** : Boucle d'amélioration itérative *(à venir)*
- 🔄 **RAG Agent** : Agent avec Retrieval-Augmented Generation *(à venir)*
- 🔄 **Custom Agent** : Logique personnalisée avec orchestration spécifique *(à venir)*

## Prérequis

- **Python** : Version 3.10 ou supérieure
- **Gestionnaire de paquets** : Poetry ou uv (recommandé)
- **LangChain** : Version 0.1.0 ou supérieure
- **LangGraph** : Version 0.1.0 ou supérieure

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

