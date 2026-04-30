"""
User Preferences Utility for Chat Service
Handles domain preference fetching
"""

import os
import httpx
from typing import Optional
from shared.config.logger import get_logger

logger = get_logger(__name__)


async def get_user_domain_preference(user_id: Optional[str], api_url: Optional[str] = None) -> str:
    """
    Get user's domain preference from backend API
    
    Args:
        user_id: User ID (email)
        api_url: Backend API URL (optional, will use environment variable if not provided)
        
    Returns:
        Domain preference string (default: 'general')
    """
    if not user_id:
        logger.warn('No user ID provided, using default domain')
        return 'general'
    
    # Get API URL from environment or parameter
    if not api_url:
        api_url = os.getenv("API_URL", "http://localhost:8000")
    
    try:
        # Make request to domain preference endpoint
        # Note: This assumes the endpoint is available via the main backend or gateway
        endpoint = f"{api_url}/get_domain_preference/{user_id}"
        
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(endpoint)
            
            if response.status_code == 200:
                data = response.json()
                # Handle both array and object responses
                if isinstance(data, list) and len(data) > 0:
                    domain = data[0].get('domain_preference') or data[0].get('domain_use_case', 'general')
                elif isinstance(data, dict):
                    domain = data.get('domain_preference') or data.get('domain_use_case', 'general')
                else:
                    domain = 'general'
                
                logger.debug(f'Resolved domain preference from API: {domain}')
                return domain
            elif response.status_code == 404:
                logger.debug('No domain preference found, using default')
                return 'general'
            elif response.status_code == 503:
                logger.warn('Database service unavailable, using default domain')
                return 'general'
            else:
                logger.error(f'Failed to get domain preference: Status {response.status_code}')
                return 'general'
                
    except httpx.TimeoutException:
        logger.warn('Domain preference request timed out, using default domain')
        return 'general'
    except Exception as e:
        logger.error(f'Error fetching domain preference: {e}')
        return 'general'

