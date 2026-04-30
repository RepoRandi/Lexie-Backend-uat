"""
Shared configuration module
Exports environment configuration
"""
import sys
import os

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

# Import and re-export env_config
try:
    from shared.config.env_config import (
        GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_GENAI_USE_VERTEXAI,
        SUPABASE_URL, SUPABASE_SERVICE_KEY, CORPUS_NAME, ENVIRONMENT,
        SSL_KEYFILE, SSL_CERTFILE
    )
except ImportError:
    # Fallback to direct import if env_config is in root (legacy support)
    try:
        from shared.config.env_config import (
            GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, GOOGLE_GENAI_USE_VERTEXAI,
            SUPABASE_URL, SUPABASE_SERVICE_KEY, CORPUS_NAME, ENVIRONMENT,
            SSL_KEYFILE, SSL_CERTFILE
        )
    except ImportError:
        # Final fallback - use environment variables directly
        GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
        GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
        GOOGLE_GENAI_USE_VERTEXAI = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true").lower() == "true"
        SUPABASE_URL = os.getenv("SUPABASE_URL", "")
        SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
        CORPUS_NAME = os.getenv("CORPUS_NAME", "placeholder")
        ENVIRONMENT = os.getenv("ENVIRONMENT")
        SSL_KEYFILE = os.getenv("SSL_KEYFILE", "")
        SSL_CERTFILE = os.getenv("SSL_CERTFILE", "")

__all__ = [
    'GOOGLE_CLOUD_PROJECT', 'GOOGLE_CLOUD_LOCATION', 'GOOGLE_GENAI_USE_VERTEXAI',
    'SUPABASE_URL', 'SUPABASE_SERVICE_KEY', 'CORPUS_NAME', 'ENVIRONMENT',
    'SSL_KEYFILE', 'SSL_CERTFILE'
]
