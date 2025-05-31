from .utils import client
from fastapi import status

def test_equal_or_not_equal():
    assert type("Hello") is not int

def test_return_health_check():
    response = client.get("/")

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"Hello": "BelAI"}