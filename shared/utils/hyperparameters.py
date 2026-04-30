"""
Gemini Hyperparameters Manager
Manages temperature and Google Search settings dynamically based on domain use case.
"""

class GeminiHyperparameters:
    def __init__(self):
        # Define temperature settings for different domains
        self.temperature_settings = {
            "general": {
                "chat": 1.0,
                "edit": 1.0
            },
            "legal": {
                "chat": 0.0,
                "edit": 0.0
            },
            "insurance": {
                "chat": 0.7,
                "edit": 0.7
            },
            "academia": {
                "chat": 0.7,
                "edit": 0.7
            }
        }
        
        # Define Enterprise Web Search settings for different domains (enable everywhere)
        self.google_search_settings = {
            "general": {"chat": True, "edit": False},
            "legal": {"chat": True, "edit": False},
            "insurance": {"chat": True, "edit": False},
            "academia": {"chat": True, "edit": False},
        }
        
        # set to True when URL context is no longer experimental
        self.url_context_settings = {
            "general": {"chat": False, "edit": False},
            "legal": {"chat": False, "edit": False},
            "insurance": {"chat": False, "edit": False},
            "academia": {"chat": False, "edit": False},
        }
    
    def _resolve_operation_type(self, domain_use_case: str, operation_type: str, settings_dict: dict) -> str:
        """Agent mode uses chat hyperparameters; unknown operation falls back to chat."""
        if domain_use_case not in settings_dict:
            return "chat"
        if operation_type == "agent" or operation_type not in settings_dict[domain_use_case]:
            return "chat"
        return operation_type

    def get_temperature(self, domain_use_case: str, operation_type: str) -> float:
        """
        Get temperature setting for a specific domain and operation type.
        
        Args:
            domain_use_case (str): The domain (general, legal, medical, etc.)
            operation_type (str): The operation type (chat, edit, or agent; agent uses chat equivalents)
            
        Returns:
            float: Temperature value (0.0 to 1.0)
        """
        # Default to general if domain not found
        if domain_use_case not in self.temperature_settings:
            print(f"⚠️  Warning: Unknown domain '{domain_use_case}'. Using 'general' settings.")
            domain_use_case = "general"
        
        operation_type = self._resolve_operation_type(domain_use_case, operation_type, self.temperature_settings)
        
        temperature = self.temperature_settings[domain_use_case][operation_type]
        print(f"🎛️  Temperature set to {temperature} for domain '{domain_use_case}' {operation_type}")
        return temperature
    
    def get_google_search_enabled(self, domain_use_case: str, operation_type: str) -> bool:
        """
        Get Google Search setting for a specific domain and operation type.
        
        Args:
            domain_use_case (str): The domain (general, legal, medical, etc.)
            operation_type (str): The operation type (chat, edit, or agent; agent uses chat equivalents)
            
        Returns:
            bool: True if Google Search should be enabled, False otherwise
        """
        # Default to general if domain not found
        if domain_use_case not in self.google_search_settings:
            print(f"⚠️  Warning: Unknown domain '{domain_use_case}'. Using 'general' settings.")
            domain_use_case = "general"
        
        operation_type = self._resolve_operation_type(domain_use_case, operation_type, self.google_search_settings)
        
        enabled = self.google_search_settings[domain_use_case][operation_type]
        print(f"🔍 Enterprise Web Search {'enabled' if enabled else 'disabled'} for domain '{domain_use_case}' {operation_type}")
        return enabled
    
    def get_url_context_enabled(self, domain_use_case: str, operation_type: str) -> bool:
        """Agent uses chat equivalents for URL context."""
        # Default to general if domain not found
        if domain_use_case not in self.url_context_settings:
            print(f"⚠️  Warning: Unknown domain '{domain_use_case}'. Using 'general' settings.")
            domain_use_case = "general"
        
        operation_type = self._resolve_operation_type(domain_use_case, operation_type, self.url_context_settings)
        
        enabled = self.url_context_settings[domain_use_case][operation_type]
        print(f"🔗 URL Context {'enabled' if enabled else 'disabled'} for domain '{domain_use_case}' {operation_type}")
        return enabled
    
    def get_available_domains(self) -> list:
        """
        Get list of available domains.
        
        Returns:
            list: List of available domain names
        """
        return list(self.temperature_settings.keys())
    
    def update_temperature(self, domain_use_case: str, operation_type: str, temperature: float):
        """
        Update temperature setting for a specific domain and operation type.
        
        Args:
            domain_use_case (str): The domain
            operation_type (str): The operation type (chat or edit)
            temperature (float): New temperature value (0.0 to 1.0)
        """
        if domain_use_case not in self.temperature_settings:
            self.temperature_settings[domain_use_case] = {}
        
        if operation_type not in self.temperature_settings[domain_use_case]:
            self.temperature_settings[domain_use_case][operation_type] = 0.0
        
        self.temperature_settings[domain_use_case][operation_type] = temperature
        print(f"✅ Updated temperature for '{domain_use_case}' {operation_type} to {temperature}")
    
    def update_google_search(self, domain_use_case: str, operation_type: str, enabled: bool):
        """
        Update Google Search setting for a specific domain and operation type.
        
        Args:
            domain_use_case (str): The domain
            operation_type (str): The operation type (chat or edit)
            enabled (bool): Whether Google Search should be enabled
        """
        if domain_use_case not in self.google_search_settings:
            self.google_search_settings[domain_use_case] = {}
        
        if operation_type not in self.google_search_settings[domain_use_case]:
            self.google_search_settings[domain_use_case][operation_type] = False
        
        self.google_search_settings[domain_use_case][operation_type] = enabled
        print(f"✅ Updated Google Search for '{domain_use_case}' {operation_type} to {'enabled' if enabled else 'disabled'}")
    
    def print_current_settings(self):
        """
        Print current hyperparameter settings for debugging.
        """
        print("\n🎛️  Current Gemini Hyperparameters:")
        print("=" * 50)
        
        for domain in self.temperature_settings:
            print(f"\n📊 Domain: {domain.upper()}")
            for operation in ["chat", "edit"]:
                temp = self.temperature_settings[domain].get(operation, 0.0)
                search = self.google_search_settings[domain].get(operation, False)
                print(f"  {operation.capitalize()}: Temperature={temp}, Enterprise Web Search={'ON' if search else 'OFF'}")
        
        print("=" * 50)


# Create a global instance
hyperparameters = GeminiHyperparameters() 