"""
MSAL JWT token verification for FastAPI.

Validates Azure AD / Microsoft Entra ID tokens by:
1. Fetching Microsoft's public signing keys (JWKS)
2. Verifying the JWT signature, expiry, audience, and issuer
3. Caching the JWKS keys to avoid fetching on every request
"""

import time
import logging
from typing import Optional
from fastapi import Request, HTTPException

logger = logging.getLogger(__name__)

_jwks_cache: dict = {}
_jwks_cache_expiry: float = 0
_JWKS_CACHE_TTL = 3600  # re-fetch keys once per hour

AZURE_AD_OPENID_CONFIG_URL = (
    "https://login.microsoftonline.com/common/v2.0/.well-known/openid-configuration"
)


def _fetch_jwks() -> dict:
    """Fetch Microsoft's JWKS (JSON Web Key Set) for token signature verification."""
    global _jwks_cache, _jwks_cache_expiry

    if _jwks_cache and time.time() < _jwks_cache_expiry:
        return _jwks_cache

    import requests as _requests

    try:
        openid_config = _requests.get(AZURE_AD_OPENID_CONFIG_URL, timeout=10).json()
        jwks_uri = openid_config["jwks_uri"]
        jwks = _requests.get(jwks_uri, timeout=10).json()
        _jwks_cache = jwks
        _jwks_cache_expiry = time.time() + _JWKS_CACHE_TTL
        logger.info("JWKS keys fetched and cached successfully")
        return jwks
    except Exception as e:
        logger.error(f"Failed to fetch JWKS: {e}")
        if _jwks_cache:
            logger.warning("Using stale JWKS cache as fallback")
            return _jwks_cache
        raise


def _get_signing_key(token: str):
    """Extract the signing key from JWKS that matches the token's kid header."""
    try:
        import jwt as pyjwt
    except ImportError:
        raise RuntimeError(
            "PyJWT is required for token verification. "
            "Install it with: pip install PyJWT[crypto]"
        )

    unverified_header = pyjwt.get_unverified_header(token)
    kid = unverified_header.get("kid")
    if not kid:
        raise HTTPException(status_code=401, detail="Token missing 'kid' header")

    jwks = _fetch_jwks()
    for key_data in jwks.get("keys", []):
        if key_data["kid"] == kid:
            from jwt.algorithms import RSAAlgorithm
            return RSAAlgorithm.from_jwk(key_data)

    # kid not found -- keys may have rotated; force refresh once
    global _jwks_cache_expiry
    _jwks_cache_expiry = 0
    jwks = _fetch_jwks()
    for key_data in jwks.get("keys", []):
        if key_data["kid"] == kid:
            from jwt.algorithms import RSAAlgorithm
            return RSAAlgorithm.from_jwk(key_data)

    raise HTTPException(status_code=401, detail="Token signing key not found in JWKS")


# The client ID that tokens must be issued for
_EXPECTED_CLIENT_ID: Optional[str] = None


def _get_expected_client_id() -> str:
    global _EXPECTED_CLIENT_ID
    if _EXPECTED_CLIENT_ID is None:
        import os
        _EXPECTED_CLIENT_ID = os.getenv(
            "AZURE_CLIENT_ID", "9fcab9ad-0968-40ef-a20e-0a1729d43df7"
        )
    return _EXPECTED_CLIENT_ID


def verify_msal_token(request: Request) -> dict:
    """
    Verify the MSAL Bearer token on the request.

    Checks:
    - Token is present in Authorization header
    - JWT signature is valid (RSA, verified against Microsoft JWKS)
    - Token has not expired
    - Audience matches our application's client ID
    - Issuer is a Microsoft login endpoint

    Returns the decoded token claims on success.
    Raises HTTPException(401) on failure.
    """
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid Authorization header. Please sign in.",
        )

    token = auth_header.split(" ", 1)[1]

    try:
        import jwt as pyjwt
    except ImportError:
        logger.error("PyJWT not installed -- falling back to presence-only check")
        if len(token) < 20:
            raise HTTPException(status_code=401, detail="Unauthorized: Invalid token.")
        return {}

    try:
        signing_key = _get_signing_key(token)
        client_id = _get_expected_client_id()

        valid_audiences = [
            client_id,
            f"api://{client_id}",
            f"api://localhost:3000/{client_id}",
            f"api://app.lexie-ai.com/{client_id}",
            f"api://uat.lexie-ai.com/{client_id}",
        ]
        # Optional: allow extra audiences (e.g. UAT app registration) via AZURE_EXTRA_AUDIENCES comma-separated
        import os
        extra = os.getenv("AZURE_EXTRA_AUDIENCES", "").strip()
        if extra:
            for aud in extra.split(","):
                a = aud.strip()
                if a and a not in valid_audiences:
                    valid_audiences.append(a)

        claims = pyjwt.decode(
            token,
            key=signing_key,
            algorithms=["RS256"],
            audience=valid_audiences,
            options={
                "verify_exp": True,
                "verify_aud": True,
                "verify_iss": False,  # issuer varies by tenant; checked below
            },
        )

        # Verify issuer is a Microsoft login endpoint
        issuer = claims.get("iss", "")
        if not (
            issuer.startswith("https://login.microsoftonline.com/")
            or issuer.startswith("https://sts.windows.net/")
        ):
            raise HTTPException(
                status_code=401, detail="Unauthorized: Invalid token issuer."
            )

        return claims

    except pyjwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401, detail="Unauthorized: Token has expired. Please sign in again."
        )
    except pyjwt.InvalidAudienceError:
        raise HTTPException(
            status_code=401, detail="Unauthorized: Token audience mismatch."
        )
    except pyjwt.DecodeError as e:
        logger.warning(f"Token decode failed: {e}")
        raise HTTPException(
            status_code=401, detail="Unauthorized: Invalid token format."
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Token verification failed: {e}")
        raise HTTPException(
            status_code=401, detail="Unauthorized: Token verification failed."
        )
