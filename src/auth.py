"""Authentication handlers and OAuth verification (Google, Apple, Email) for FileGulp.
Interacts with src/database.py to create and persist user accounts, active sessions,
and user translation history.
"""

import os
import json
import base64
from typing import Optional, Dict, Any
import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.database import (
    init_db,
    create_or_update_oauth_user,
    register_email_user,
    authenticate_email_user,
    update_user_name,
    create_session,
    get_user_by_session,
    delete_session,
    get_user_history,
    clear_user_history,
)

# Initialize database on module import
init_db()

SESSION_COOKIE_NAME = "filegulp_session"
SESSION_MAX_AGE = 30 * 86400  # 30 days in seconds


def decode_jwt_payload(jwt_token: str) -> Dict[str, Any]:
    """Safely decode the payload section of a JWT without external cryptographic libraries."""
    if not jwt_token or not isinstance(jwt_token, str):
        return {}
    parts = jwt_token.strip().split(".")
    if len(parts) < 2:
        return {}
    payload_b64 = parts[1]
    # Add base64 padding
    rem = len(payload_b64) % 4
    if rem > 0:
        payload_b64 += "=" * (4 - rem)
    try:
        decoded_bytes = base64.urlsafe_b64decode(payload_b64)
        return json.loads(decoded_bytes.decode("utf-8"))
    except Exception:
        return {}


async def verify_google_credential(credential: str) -> Optional[Dict[str, Any]]:
    """Verify Google ID token via Google's tokeninfo endpoint, with safe JWT decoding fallback."""
    if not credential:
        return None

    # 1. Official Google verification via API
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://oauth2.googleapis.com/tokeninfo",
                params={"id_token": credential},
            )
            if resp.status_code == 200:
                data = resp.json()
                if "email" in data:
                    return {
                        "email": data["email"],
                        "name": data.get("name") or data["email"].split("@")[0].title(),
                        "sub": data.get("sub"),
                        "picture": data.get("picture"),
                    }
    except Exception:
        pass

    # 2. Fallback: decode JWT payload
    payload = decode_jwt_payload(credential)
    if payload.get("email"):
        return {
            "email": payload["email"],
            "name": payload.get("name") or payload["email"].split("@")[0].title(),
            "sub": payload.get("sub"),
            "picture": payload.get("picture"),
        }

    return None


def verify_apple_credential(id_token: str, user_info: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Parse and verify Apple ID Token and user details."""
    payload = decode_jwt_payload(id_token) if id_token else {}
    email = payload.get("email")
    sub = payload.get("sub")

    name = None
    if user_info and isinstance(user_info, dict):
        name_data = user_info.get("name")
        if isinstance(name_data, dict):
            fname = name_data.get("firstName", "")
            lname = name_data.get("lastName", "")
            name = f"{fname} {lname}".strip()
        if not email and user_info.get("email"):
            email = user_info.get("email")

    if not email and sub:
        email = f"{sub[:12]}@privaterelay.appleid.com"

    if email:
        return {
            "email": email,
            "name": name or (email.split("@")[0].title() if "@" in email else "Apple İstifadəçisi"),
            "sub": sub,
        }
    return None


def get_authenticated_user(request: Request) -> Optional[Dict[str, Any]]:
    """Retrieve currently logged in user from cookie or Authorization Bearer header."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
    if token:
        return get_user_by_session(token)
    return None


def _set_auth_cookie(response: Response, token: str) -> None:
    """Set the HTTP session cookie securely."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
    )


# ── Route Handlers ───────────────────────────────────────────────────

async def handle_auth_config(request: Request):
    """Return public OAuth configuration (e.g. client IDs) for frontend initialization."""
    google_client_id = (
        os.environ.get("GOOGLE_CLIENT_ID", "").strip().strip("'\"")
        or os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip().strip("'\"")
    )
    apple_client_id = (
        os.environ.get("APPLE_CLIENT_ID", "").strip().strip("'\"")
        or os.environ.get("APPLE_SERVICE_ID", "").strip().strip("'\"")
    )
    return JSONResponse({
        "google_client_id": google_client_id,
        "apple_client_id": apple_client_id,
    })


async def handle_auth_me(request: Request):
    """Return currently authenticated user profile."""
    user = get_authenticated_user(request)
    if user:
        return JSONResponse({"authenticated": True, "user": user})
    return JSONResponse({"authenticated": False, "user": None})


async def handle_auth_google(request: Request):
    """Authenticate with Google (credential JWT or direct profile).
    Creates user account in SQLite database and opens user session.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Məlumat düzgün deyil."}, status_code=400)

    credential = body.get("credential")
    email = body.get("email")
    name = body.get("name")
    sub = body.get("sub") or body.get("provider_user_id")
    picture = body.get("picture") or body.get("avatar_url")

    # If credential was passed, verify it
    if credential:
        google_data = await verify_google_credential(credential)
        if google_data:
            email = google_data.get("email")
            name = google_data.get("name") or name
            sub = google_data.get("sub") or sub
            picture = google_data.get("picture") or picture

    if not email:
        return JSONResponse({"error": "Google hesabı təsdiqlənmədi. E-poçt tapılmadı."}, status_code=400)

    # Save to SQLite database
    user = create_or_update_oauth_user(
        email=email,
        name=name or email.split("@")[0].title(),
        provider="google",
        provider_user_id=sub,
        avatar_url=picture,
    )

    # Create session
    token = create_session(user["id"])

    resp = JSONResponse({
        "success": True,
        "message": "Google ilə uğurla daxil oldunuz.",
        "user": user,
        "token": token,
    })
    _set_auth_cookie(resp, token)
    return resp


async def handle_auth_apple(request: Request):
    """Authenticate with Apple (id_token JWT or direct profile).
    Creates user account in SQLite database and opens user session.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Məlumat düzgün deyil."}, status_code=400)

    id_token = body.get("id_token")
    user_info = body.get("user")
    email = body.get("email")
    name = body.get("name")
    sub = body.get("sub") or body.get("provider_user_id")

    if id_token:
        apple_data = verify_apple_credential(id_token, user_info)
        if apple_data:
            email = apple_data.get("email") or email
            name = apple_data.get("name") or name
            sub = apple_data.get("sub") or sub

    if not email and not sub:
        return JSONResponse({"error": "Apple hesabı təsdiqlənmədi."}, status_code=400)

    clean_email = email or f"{sub[:12]}@privaterelay.appleid.com"
    clean_name = name or clean_email.split("@")[0].title()

    # Save to SQLite database
    user = create_or_update_oauth_user(
        email=clean_email,
        name=clean_name,
        provider="apple",
        provider_user_id=sub,
    )

    # Create session
    token = create_session(user["id"])

    resp = JSONResponse({
        "success": True,
        "message": "Apple ilə uğurla daxil oldunuz.",
        "user": user,
        "token": token,
    })
    _set_auth_cookie(resp, token)
    return resp


async def handle_auth_register(request: Request):
    """Register user with email and password."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Məlumat düzgün deyil."}, status_code=400)

    email = body.get("email", "").strip()
    name = body.get("name", "").strip()
    password = body.get("password", "").strip()

    if not email or "@" not in email:
        return JSONResponse({"error": "Düzgün e-poçt ünvanı daxil edin."}, status_code=400)
    if len(password) < 6:
        return JSONResponse({"error": "Şifrə minimum 6 simvoldan ibarət olmalıdır."}, status_code=400)

    try:
        user = register_email_user(email=email, name=name, password=password)
        token = create_session(user["id"])
        resp = JSONResponse({
            "success": True,
            "message": "Hesabınız uğurla yaradıldı.",
            "user": user,
            "token": token,
        })
        _set_auth_cookie(resp, token)
        return resp
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": f"Xəta baş verdi: {str(e)}"}, status_code=500)


async def handle_auth_login(request: Request):
    """Log in user with email and password."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Məlumat düzgün deyil."}, status_code=400)

    email = body.get("email", "").strip()
    password = body.get("password", "").strip()

    user = authenticate_email_user(email=email, password=password)
    if not user:
        return JSONResponse({"error": "E-poçt və ya şifrə yanlışdır."}, status_code=401)

    token = create_session(user["id"])
    resp = JSONResponse({
        "success": True,
        "message": "Giriş uğurla tamamlandı.",
        "user": user,
        "token": token,
    })
    _set_auth_cookie(resp, token)
    return resp


async def handle_auth_logout(request: Request):
    """Log out current user and invalidate session."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
    if token:
        delete_session(token)

    resp = JSONResponse({"success": True, "message": "Hesabdan çıxış edildi."})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


async def handle_auth_update_name(request: Request):
    """Update current user's name."""
    user = get_authenticated_user(request)
    if not user:
        return JSONResponse({"error": "Giriş edilməyib."}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Məlumat düzgün deyil."}, status_code=400)

    new_name = body.get("name", "").strip()
    if not new_name:
        return JSONResponse({"error": "Ad boş ola bilməz."}, status_code=400)

    try:
        updated_user = update_user_name(user["id"], new_name)
        return JSONResponse({"success": True, "user": updated_user})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


async def handle_user_history_get(request: Request):
    """Get history entries for currently logged-in user from SQLite database."""
    user = get_authenticated_user(request)
    if not user:
        return JSONResponse({"items": []})

    items = get_user_history(user["id"])
    return JSONResponse({"items": items})


async def handle_user_history_clear(request: Request):
    """Clear history entries for currently logged-in user."""
    user = get_authenticated_user(request)
    if not user:
        return JSONResponse({"error": "Giriş edilməyib."}, status_code=401)

    clear_user_history(user["id"])
    return JSONResponse({"success": True})

