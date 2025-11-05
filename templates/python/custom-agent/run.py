#!/usr/bin/env python3
"""Script pour lancer l'agent personnalisé de manière interactive."""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.custom_agent.agent import agent_graph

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
    
    print("🤖 Agent Personnalisé démarré!")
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
            print("\n🤔 Génération et traitement en cours...\n")
            
            response_text = ""
            async for event in agent_graph.astream(
                {"messages": [message]},
                config=config,
                stream_mode="values"
            ):
                if "current_story" in event and event["current_story"]:
                    print(f"📖 Histoire actuelle: {event['current_story']}\n")
                    response_text = event["current_story"]
                
                if "tone_check_result" in event:
                    tone = event["tone_check_result"]
                    print(f"🎭 Ton détecté: {tone}\n")
            
            if response_text:
                print(f"📄 Histoire finale: {response_text}\n")
            else:
                print("Agent: (Pas de réponse)\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())



