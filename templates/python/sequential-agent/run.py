#!/usr/bin/env python3
"""Script pour lancer l'agent séquentiel de manière interactive."""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.sequential_agent.agent import agent_graph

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
    
    print("🤖 Agent Séquentiel démarré!")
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
            print("\n🤔 Traitement en cours (Writer → Reviewer → Refiner)...\n")
            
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
                
                # Afficher le contenu final quand disponible
                if "final_content" in event and event["final_content"]:
                    print(f"Agent: {event['final_content']}\n")
                    response_text = event["final_content"]
            
            if not response_text:
                print("Agent: (Pas de réponse)\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())



