"""
Environment Configuration Helper

This module centralizes all environment variable loading and validation.
It should be imported before any other helper modules that require environment variables.
"""

import os
import sys
from dotenv import load_dotenv
from typing import Dict, Any, Optional
import logging

# Configure logging
logger = logging.getLogger(__name__)

def load_environment():
    """Load environment variables from .env file with error handling"""
    try:
        load_dotenv()
        logger.info("✅ .env file loaded successfully")
    except Exception as e:
        logger.warning(f"⚠️  Error loading .env file: {e}")
        logger.info("ℹ️  Continuing with system environment variables only")

def get_env_var(key: str, default: Optional[str] = None, required: bool = False) -> str:
    """Get environment variable with fallback and optional requirement check"""
    value = os.getenv(key, default)
    
    if required and not value:
        logger.warning(f"⚠️  Required environment variable '{key}' is not set")
        # Don't raise error, just return empty string and let caller handle it
    
    return value or ""

def validate_environment() -> Dict[str, Any]:
    """Validate environment configuration with graceful fallbacks"""
    # Define all environment variables with their requirements
    env_config = {
        # Google Cloud Configuration
        "GOOGLE_CLOUD_PROJECT": get_env_var("GOOGLE_CLOUD_PROJECT"),
        "GOOGLE_CLOUD_LOCATION": get_env_var("GOOGLE_CLOUD_LOCATION", "global"),
        "GOOGLE_GENAI_USE_VERTEXAI": get_env_var("GOOGLE_GENAI_USE_VERTEXAI", "true"),
        
        # Supabase Configuration
        "SUPABASE_URL": get_env_var("SUPABASE_URL"),
        "SUPABASE_SERVICE_KEY": get_env_var("SUPABASE_SERVICE_KEY"),
        
        # Application Configuration
        "CORPUS_NAME": get_env_var("CORPUS_NAME", "placeholder"),
        "ENVIRONMENT": get_env_var("ENVIRONMENT", "production"),
        
        # API Keys
        "GEMINI_API_KEY": get_env_var("GEMINI_API_KEY", ""),
        
        # User Configuration (for development SSL)
        "USER": get_env_var("USER", ""),
    }
    
    # Convert string boolean to actual boolean
    env_config["GOOGLE_GENAI_USE_VERTEXAI"] = env_config["GOOGLE_GENAI_USE_VERTEXAI"].lower() == "true"
    
    return env_config

def check_missing_variables(env_config: Dict[str, Any]) -> list[str]:
    """Check for missing required variables without exiting"""
    required_vars = ["SUPABASE_URL", "SUPABASE_SERVICE_KEY"]
    missing = []
    
    for var in required_vars:
        if not env_config.get(var):
            missing.append(var)
    
    return missing

def get_ssl_cert_paths() -> tuple[Optional[str], Optional[str]]:
    """Get SSL certificate paths with error handling"""
    try:
        # On Windows, use USERNAME; on Unix-like systems, use USER
        import platform
        operating_system = platform.system().lower()
        user = os.getenv("USERNAME" if operating_system == "windows" else "USER")
        if not user:
            return None, None
        
        ssl_keyfile = f"C:\\Users\\{user}\\.office-addin-dev-certs\\localhost.key"
        ssl_certfile = f"C:\\Users\\{user}\\.office-addin-dev-certs\\localhost.crt"
        
        if os.path.exists(ssl_keyfile) and os.path.exists(ssl_certfile):
            logger.info("✅ SSL certificates found")
            return ssl_keyfile, ssl_certfile
        else:
            logger.info("ℹ️  SSL certificates not found - will use HTTP")
            return None, None
    except Exception as e:
        logger.warning(f"⚠️  Error checking SSL certificates: {e}")
        return None, None

# Load environment when module is imported
load_environment()

# Validate and export environment configuration
try:
    ENV_CONFIG = validate_environment()
    missing_vars = check_missing_variables(ENV_CONFIG)
    
    if not missing_vars:
        logger.info("✅ All environment variables loaded successfully")
    else:
        logger.warning(f"⚠️  Missing required environment variables: {', '.join(missing_vars)}")
        logger.warning("⚠️  Some features may not work correctly")
        # Don't exit - let the application decide how to handle missing variables
        
except Exception as e:
    logger.error(f"❌ Environment validation failed: {e}")
    logger.warning("⚠️  Application may not function correctly")
    # Don't exit - use fallback values instead

# Export commonly used variables for convenience
GOOGLE_CLOUD_PROJECT = ENV_CONFIG.get("GOOGLE_CLOUD_PROJECT", "")
GOOGLE_CLOUD_LOCATION = ENV_CONFIG.get("GOOGLE_CLOUD_LOCATION", "global")
GOOGLE_GENAI_USE_VERTEXAI = ENV_CONFIG.get("GOOGLE_GENAI_USE_VERTEXAI", True)
SUPABASE_URL = ENV_CONFIG.get("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = ENV_CONFIG.get("SUPABASE_SERVICE_KEY", "")
CORPUS_NAME = ENV_CONFIG.get("CORPUS_NAME", "placeholder")
ENVIRONMENT = ENV_CONFIG.get("ENVIRONMENT", "production")
GEMINI_API_KEY = ENV_CONFIG.get("GEMINI_API_KEY", "")

# Export SSL certificate paths
SSL_KEYFILE, SSL_CERTFILE = get_ssl_cert_paths()

# Log final configuration status
def log_configuration_summary():
    """Log a summary of the current configuration"""
    logger.info("🔧 Configuration Summary:")
    logger.info(f"   Environment: {ENVIRONMENT}")
    logger.info(f"   Google Cloud Project: {'✅ Set' if GOOGLE_CLOUD_PROJECT else '❌ Not set'}")
    logger.info(f"   Google Cloud Location: {GOOGLE_CLOUD_LOCATION}")
    logger.info(f"   Supabase URL: {'✅ Set' if SUPABASE_URL else '❌ Not set'}")
    logger.info(f"   Supabase Key: {'✅ Set' if SUPABASE_SERVICE_KEY else '❌ Not set'}")
    logger.info(f"   Corpus Name: {'✅ Set' if CORPUS_NAME else '❌ Not set'}")
    logger.info(f"   SSL Certificates: {'✅ Available' if SSL_KEYFILE and SSL_CERTFILE else '❌ Not available'}")

# Log configuration summary
log_configuration_summary()
