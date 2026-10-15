"""Tests for database layer, user authentication, OAuth creation, and session persistence."""

import os
import tempfile
import pytest
from src.database import (
    init_db,
    create_or_update_oauth_user,
    register_email_user,
    authenticate_email_user,
    create_session,
    get_user_by_session,
    delete_session,
    update_user_name,
    add_user_history_entry,
    get_user_history,
    clear_user_history,
)


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_oauth_user_creation_and_update(temp_db):
    # Create Google user
    user = create_or_update_oauth_user(
        email="testgoogle@example.com",
        name="Google Test User",
        provider="google",
        provider_user_id="google_123456",
        avatar_url="https://lh3.googleusercontent.com/avatar.jpg",
        db_path=temp_db,
    )
    assert user["id"] > 0
    assert user["email"] == "testgoogle@example.com"
    assert user["name"] == "Google Test User"
    assert user["provider"] == "google"
    assert user["avatar_url"] == "https://lh3.googleusercontent.com/avatar.jpg"

    # Same user logs in again (update last_login)
    updated = create_or_update_oauth_user(
        email="testgoogle@example.com",
        name="Google Test User Updated",
        provider="google",
        db_path=temp_db,
    )
    assert updated["id"] == user["id"]
    assert updated["name"] == "Google Test User Updated"


def test_apple_user_creation(temp_db):
    user = create_or_update_oauth_user(
        email="appleuser@privaterelay.appleid.com",
        name="Apple User",
        provider="apple",
        provider_user_id="apple_sub_987",
        db_path=temp_db,
    )
    assert user["id"] > 0
    assert user["provider"] == "apple"
    assert user["email"] == "appleuser@privaterelay.appleid.com"


def test_email_user_registration_and_login(temp_db):
    user = register_email_user(
        email="local@example.com",
        name="Local Tester",
        password="secretpassword123",
        db_path=temp_db,
    )
    assert user["email"] == "local@example.com"

    # Duplicate registration should raise error
    with pytest.raises(ValueError):
        register_email_user("local@example.com", "Duplicate", "pass123456", db_path=temp_db)

    # Login with right password
    auth_user = authenticate_email_user("local@example.com", "secretpassword123", db_path=temp_db)
    assert auth_user is not None
    assert auth_user["id"] == user["id"]

    # Login with wrong password
    assert authenticate_email_user("local@example.com", "wrongpass", db_path=temp_db) is None


def test_session_lifecycle(temp_db):
    user = create_or_update_oauth_user("session@test.com", "Session User", "google", db_path=temp_db)
    token = create_session(user["id"], days_valid=7, db_path=temp_db)
    assert len(token) > 20

    # Retrieve user by session
    found_user = get_user_by_session(token, db_path=temp_db)
    assert found_user is not None
    assert found_user["id"] == user["id"]

    # Logout
    deleted = delete_session(token, db_path=temp_db)
    assert deleted is True

    # After logout, session should be invalid
    assert get_user_by_session(token, db_path=temp_db) is None


def test_user_history(temp_db):
    user = create_or_update_oauth_user("hist@test.com", "History User", "google", db_path=temp_db)
    entry = add_user_history_entry(
        user_id=user["id"],
        filename="article.pdf",
        pages=5,
        size_bytes=10240,
        download_url="/api/download/123",
        preview_text="Bu tərcümə olunmuş mətndir.",
        db_path=temp_db,
    )
    assert entry["id"] > 0

    history = get_user_history(user["id"], db_path=temp_db)
    assert len(history) == 1
    assert history[0]["filename"] == "article.pdf"

    clear_user_history(user["id"], db_path=temp_db)
    assert len(get_user_history(user["id"], db_path=temp_db)) == 0

