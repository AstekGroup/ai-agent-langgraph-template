#!/usr/bin/env python3
"""Script pour lancer l'agent parallèle de manière interactive."""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.parallel_agent.agent import agent_graph

# Charger le fichier .env
env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    print("⚠️  Avertissement: fichier .env introuvable. Assurez-vous qu'il existe et contient OPENAI_API_KEY ou ANTHROPIC_API_KEY")


async def main():
    """Fonction principale pour lancer l'agent."""
    # Configuration de la session
    config = {
        "configurable": {
            "thread_id": "default"
        }
    }
    
    print("🤖 Agent Parallèle démarré!")
    print("💡 Tapez 'quit' ou 'exit' pour quitter\n")
    
    while True:
        try:
            # Demander une question à l'utilisateur
            user_input = input("Vous: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Au revoir!")
                break
            
            if not user_input:
                continue
            
            # Créer le message
            message = HumanMessage(content=user_input)
            
            # Exécuter l'agent avec streaming
            print("\n🤔 Recherche parallèle en cours (3 chercheurs → Fusion)...\n")
            
            response_text = ""
            async for event in agent_graph.astream(
                {"messages": [message]},
                config=config,
                stream_mode="values"
            ):
                if "messages" in event:
                    last_message = event["messages"][-1]
                    if hasattr(last_message, "content"):
                        if last_message.content:
                            response_text = last_message.content
                
                # Afficher le rapport de synthèse quand disponible
                if "synthesis_report" in event and event["synthesis_report"]:
                    print(f"Agent: {event['synthesis_report']}\n")
                    response_text = event["synthesis_report"]
            
            if not response_text:
                print("Agent: (Pas de réponse)\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())



