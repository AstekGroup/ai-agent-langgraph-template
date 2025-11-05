#!/usr/bin/env python3
"""Script pour lancer l'agent simple de manière interactive."""

import asyncio
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from src.simple_agent.agent import agent_graph

# Charger le fichier .env
env_path = Path(__file__).parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    print("⚠️  Avertissement: fichier .env introuvable. Assurez-vous qu'il existe et contient OPENAI_API_KEY, ANTHROPIC_API_KEY ou GOOGLE_API_KEY")


def extract_text_from_content(content):
    """Extrait le texte du contenu, gérant les différents formats de réponse."""
    if content is None:
        return ""
    
    # Si c'est une chaîne, la retourner directement
    if isinstance(content, str):
        return content
    
    # Si c'est une liste (format Gemini avec dicts)
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict):
                # Format Gemini: {'type': 'text', 'text': '...'}
                if item.get('type') == 'text' and 'text' in item:
                    texts.append(item['text'])
                # Format avec 'content' key
                elif 'content' in item:
                    texts.append(str(item['content']))
            elif isinstance(item, str):
                texts.append(item)
        return "\n".join(texts) if texts else ""
    
    # Si c'est un dictionnaire
    if isinstance(content, dict):
        # Format Gemini: {'type': 'text', 'text': '...'}
        if content.get('type') == 'text' and 'text' in content:
            return content['text']
        # Autre format dict
        return json.dumps(content, ensure_ascii=False, indent=2)
    
    # Sinon, convertir en string
    return str(content)


async def main():
    """Fonction principale pour lancer l'agent."""
    # Configuration de la session
    config = {
        "configurable": {
            "thread_id": "default"
        }
    }
    
    print("🤖 Agent Simple démarré!")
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
            print("\n🤔 Traitement en cours...\n")
            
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
                            extracted_text = extract_text_from_content(last_message.content)
                            if extracted_text:
                                response_text = extracted_text
                                print(f"Agent: {response_text}\n")
            
            if not response_text:
                print("Agent: (Pas de réponse)\n")
                
        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())

