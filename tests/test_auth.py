"""Integration tests for Server authentication API endpoints:
- Google OAuth login and DB user creation
- Apple OAuth login and DB user creation
- Email/Password registration and login
- Session cookies, me endpoint, and logout
"""

import os
import tempfile
import pytest
from starlette.testclient import TestClient
from server import app
from src.database import init_db


@pytest.fixture(autouse=True)
def setup_test_db(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)

    # Monkeypatch DEFAULT_DB_PATH
    import src.database as db_mod
    monkeypatch.setattr(db_mod, "DEFAULT_DB_PATH", path)
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_auth_config():
    client = TestClient(app)
    res = client.get("/api/auth/config")
    assert res.status_code == 200
    data = res.json()
    assert "google_client_id" in data
    assert "apple_client_id" in data


def test_auth_google_flow():
    client = TestClient(app)

    # Initially unauthenticated
    res_me = client.get("/api/auth/me")
    assert res_me.status_code == 200
    assert res_me.json()["authenticated"] is False

    # Sign in with Google payload
    res_google = client.post("/api/auth/google", json={
        "email": "nihathamidoff@gmail.com",
        "name": "Nihat Hamidov",
        "provider_user_id": "google_sub_001",
        "avatar_url": "https://lh3.googleusercontent.com/photo.png"
    })
    assert res_google.status_code == 200
    body = res_google.json()
    assert body["success"] is True
    assert body["user"]["email"] == "nihathamidoff@gmail.com"
    assert body["user"]["provider"] == "google"
    assert "token" in body

    # Check cookies or me
    res_me_logged = client.get("/api/auth/me")
    assert res_me_logged.status_code == 200
    assert res_me_logged.json()["authenticated"] is True
    assert res_me_logged.json()["user"]["name"] == "Nihat Hamidov"

    # Logout
    res_logout = client.post("/api/auth/logout")
    assert res_logout.status_code == 200
    assert res_logout.json()["success"] is True

    # After logout
    res_after = client.get("/api/auth/me")
    assert res_after.json()["authenticated"] is False


def test_auth_apple_flow():
    client = TestClient(app)

    res_apple = client.post("/api/auth/apple", json={
        "email": "apple.user@icloud.com",
        "name": "Apple User",
        "provider_user_id": "apple_sub_777",
    })
    assert res_apple.status_code == 200
    body = res_apple.json()
    assert body["success"] is True
    assert body["user"]["provider"] == "apple"
    assert body["user"]["email"] == "apple.user@icloud.com"


def test_auth_email_register_and_login():
    client = TestClient(app)

    # Register
    res_reg = client.post("/api/auth/register", json={
        "email": "newuser@test.az",
        "name": "Yeni İstifadəçi",
        "password": "strongPassword123"
    })
    assert res_reg.status_code == 200
    assert res_reg.json()["success"] is True

    # Duplicate registration should return 400
    res_dup = client.post("/api/auth/register", json={
        "email": "newuser@test.az",
        "name": "Yeni İstifadəçi 2",
        "password": "strongPassword123"
    })
    assert res_dup.status_code == 400

    # Logout
    client.post("/api/auth/logout")

    # Login with wrong password
    res_bad = client.post("/api/auth/login", json={
        "email": "newuser@test.az",
        "password": "wrong"
    })
    assert res_bad.status_code == 401

    # Login with correct password
    res_login = client.post("/api/auth/login", json={
        "email": "newuser@test.az",
        "password": "strongPassword123"
    })
    assert res_login.status_code == 200
    assert res_login.json()["user"]["email"] == "newuser@test.az"


def test_auth_update_name():
    client = TestClient(app)
    client.post("/api/auth/register", json={
        "email": "updatename@test.az",
        "name": "Köhnə Ad",
        "password": "password123"
    })

    res_update = client.post("/api/auth/update-name", json={"name": "Təzə Ad"})
    assert res_update.status_code == 200
    assert res_update.json()["user"]["name"] == "Təzə Ad"


def test_user_history_endpoints():
    client = TestClient(app)

    # Login
    client.post("/api/auth/google", json={
        "email": "historytester@gmail.com",
        "name": "History Tester"
    })

    # History initially empty
    res_h = client.get("/api/user/history")
    assert res_h.status_code == 200
    assert res_h.json()["items"] == []

    # Clear history endpoint
    res_clear = client.post("/api/user/history/clear")
    assert res_clear.status_code == 200
    assert res_clear.json()["success"] is True


def test_auth_google_jwt_credential():
    import base64
    import json

    client = TestClient(app)
    # Construct mock Google JWT token
    header = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({
        "iss": "https://accounts.google.com",
        "sub": "google_sub_9999",
        "email": "jwtgoogle@gmail.com",
        "name": "JWT Google User",
        "picture": "https://lh3.googleusercontent.com/test.jpg"
    }).encode()).decode().rstrip("=")
    mock_jwt = f"{header}.{payload}.mocksignature"

    res = client.post("/api/auth/google", json={"credential": mock_jwt})
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["user"]["email"] == "jwtgoogle@gmail.com"
    assert data["user"]["name"] == "JWT Google User"

