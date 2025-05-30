import os
from google import genai
from google.genai import types
from fastapi import APIRouter
from dotenv import load_dotenv

load_dotenv()
router = APIRouter(prefix="/chat", tags=["chat"])

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Initialize an empty chat log to enable the ai to remember the conversation
eng_chat_log = []
fr_chat_log = []

@router.post("/eng")
async def english_chat(message: str):
    # appends the user message to the chat log 
    eng_chat_log.append(
        types.Content(role="user", parts=[types.Part.from_text(text=message)])
    )   
    # Generates a response from the AI model using the chat log
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful and concise assistant. Answer questions clearly and directly."
        ),
        contents=eng_chat_log
    )
    # appends the AI response to the chat log
    eng_chat_log.append(
        types.Content(role="model", parts=[types.Part.from_text(text=response.text)])
    )

    return {"message": response.text.strip(), "total_tokens": response.usage_metadata.total_token_count}

    

@router.post("/fr")
async def french_chat(message: str):
    # appends the user message to the chat log 
    fr_chat_log.append(
        types.Content(role="user", parts=[types.Part.from_text(text=message)])
    )   
    # Generates a response from the AI model using the chat log
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful and concise assistant who understands french. Answer questions clearly and directly. Repond in french."
        ),
        contents=fr_chat_log
    )
    # appends the AI response to the chat log
    fr_chat_log.append(
        types.Content(role="model", parts=[types.Part.from_text(text=response.text)])
    )

    return {"message": response.text.strip(), "total_tokens": response.usage_metadata.total_token_count}


