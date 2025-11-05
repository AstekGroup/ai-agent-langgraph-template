#!/usr/bin/env python3
"""Script pour lancer l'agent en boucle de manière interactive."""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.loop_agent.agent import agent_graph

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
    
    print("🤖 Agent en Boucle démarré!")
    print("💡 Tapez 'quit' ou 'exit' pour quitter\n")
    
    while True:
        try:
            # Demander une question à l'utilisateur
            user_input = input("Vous (donnez un sujet d'histoire): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Au revoir!")
                break
            
            if not user_input:
                continue
            
            # Créer le message
            message = HumanMessage(content=f"Write a story about: {user_input}")
            
            # Exécuter l'agent avec streaming
            print("\n🤔 Génération et amélioration itérative en cours...\n")
            
            response_text = ""
            async for event in agent_graph.astream(
                {"messages": [message]},
                config=config,
                stream_mode="values"
            ):
                if "current_document" in event and event["current_document"]:
                    iteration = event.get("iteration", 0)
                    print(f"[Itération {iteration}] Document actuel: {event['current_document']}\n")
                    response_text = event["current_document"]
                
                if "should_exit" in event and event.get("should_exit"):
                    print("✅ Document satisfaisant, sortie de la boucle.\n")
            
            if response_text:
                print(f"📄 Document final: {response_text}\n")
            else:
                print("Agent: (Pas de réponse)\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())



