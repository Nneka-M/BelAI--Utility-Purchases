from dotenv import load_dotenv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
load_dotenv()
from fastapi.testclient import TestClient
from src.main import app
from google import genai



client = TestClient(app)
key = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

english_payload = {"message": "Hello"}
french_payload = {"message": "Bonjour"}


def test_english_chat_success():
    response = client.post("/chat/english", json=english_payload,
                           headers={"Authorization": f"Bearer {key}"})
    assert response.status_code == 200
    assert "reply" in response.json()
    assert isinstance(response.json()["reply"], str)


def test_french_chat_success():
    response = client.post("/chat/french", json=french_payload,
                           headers={"Authorization": f"Bearer {key}"})
    assert response.status_code == 200
    assert "reply" in response.json()
    assert isinstance(response.json()["reply"], str)
