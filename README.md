# Lexie Backend API

## Prerequisites

- **Python 3.12+** (required - not compatible with Python 3.8 or lower)
- **pip** (Python package manager)
- **Google Cloud Service Account JSON** file
- **`.env` file** with required environment variables

## Required Configuration Files

### 1. `.env` File

Create a `.env` file in the `backend/` directory with the following required variables:

```env
# Google Cloud Configuration (single source: .env; do not hardcode in code)
GOOGLE_CLOUD_PROJECT=your-project-id
# Vertex AI / Gemini region (e.g. us-central1 or global)
GOOGLE_CLOUD_LOCATION=us-central1
GOOGLE_GENAI_USE_VERTEXAI=true

# Supabase Configuration
SUPABASE_URL=your-supabase-url
SUPABASE_SERVICE_KEY=your-supabase-service-key

# Application Configuration
CORPUS_NAME=your-corpus-name
ENVIRONMENT=development

# Optional: SSL Configuration (for HTTPS in development)
SSL_KEYFILE=path/to/keyfile
SSL_CERTFILE=path/to/certfile

# Feature Flags
RAG_ENABLED=false
LLAMAINDEX_ENABLED=false
```

### 2. Google Cloud Service Account JSON

- Place your Google Cloud service account JSON file in the `backend/` directory
- Typically named `analyst-458907-dd703a905d1b.json` or similar
- Required for authentication with Google Cloud services (Vertex AI, Cloud Storage, etc.)

## Setup Instructions

1. **Navigate to backend directory:**
   ```sh
   cd backend
   ```

2. **Create Python virtual environment:**
   ```sh
   python -m venv .venv
   ```

3. **Activate virtual environment:**
   - **Windows:**
     ```sh
     .venv\Scripts\activate
     ```
   - **macOS/Linux:**
     ```sh
     source .venv/bin/activate
     ```

4. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

5. **Verify configuration files:**
   - Ensure `.env` file exists in `backend/` directory
   - Ensure Google Cloud service account JSON file is present

6. **Start the server:**
   ```sh
   uvicorn main:app --reload
   ```

   The API will be available at [http://127.0.0.1:8000](http://127.0.0.1:8000)

## Project Structure

The backend is organized into a microservices-oriented architecture:

```
backend/
├── services/          # Individual microservices
│   ├── chat/         # Chat service
│   ├── edit/         # Edit service
│   ├── text_calculation/  # Text calculation service
│   ├── document_processing/  # Document processing service
│   ├── rag/          # RAG service
│   └── ipos/         # IPOS service
├── shared/           # Shared utilities and configurations
│   ├── config/       # Configuration files
│   ├── models/       # Shared Pydantic models
│   ├── utils/        # Shared utilities
│   └── middleware/   # Shared middleware
├── gateway/          # API Gateway (future)
└── main.py          # Legacy monolithic app (still works)
```

For detailed information, see:
- `REORGANIZATION_SUMMARY.md` - Overview of the new structure
- `MIGRATION_GUIDE.md` - Guide for migrating imports

## API Endpoints

### Chat Service
- `POST /chat-lexie` - Chat with Lexie AI (streaming supported)

### Edit Service
- `POST /edit-lexie` - Edit text with Lexie AI (streaming supported)
- `POST /refine-prompt` - Refine user prompts
- `POST /process-markdown` - Process markdown text

### Text Calculation Service
- `POST /calculate-text-changes` - Calculate text differences

### Document Processing Service
- `POST /extract-markdown` - Extract markdown from documents

### RAG Service
- `POST /get-top-k` - Get top K contexts
- `POST /local-file-upload` - Upload files to RAG
- `POST /remove-from-rag` - Remove files from RAG
- `GET /corpus-files` - List corpus files

### IPOS Service
- `POST /api/direct-matching` - Direct matching
- `POST /api/similarity` - Similarity matching
- `POST /api/custom_draft` - Custom draft generation

### Utility Endpoints
- `GET /api/health` - Health check
- `GET /api/feature-flags` - Get feature flags
- `POST /save_domain_preference` - Save user domain preference
- `GET /get_domain_preference/{user_id}` - Get user domain preference

## Troubleshooting

### Python Version Issues
- Ensure Python 3.12+ is installed: `python --version`
- If you have multiple Python versions, use: `python3.12` or `py -3.12`

### Missing Configuration Files
- **`.env` file not found**: Create `.env` file in `backend/` directory with required variables
- **Google Cloud JSON not found**: Place service account JSON file in `backend/` directory

### Import Errors
- Ensure virtual environment is activated
- Run `pip install -r requirements.txt` to install all dependencies
- Check that Python 3.12+ is being used

### Service Availability
- Check `/api/health` endpoint to verify service status
- Review logs for specific service availability issues
- Ensure all required environment variables are set in `.env`

## Development

### Running in Development Mode
```sh
uvicorn main:app --reload
```

### Running with HTTPS (Development)
The server will automatically use HTTPS if SSL certificates are configured in `.env`:
- `SSL_KEYFILE` - Path to SSL key file
- `SSL_CERTFILE` - Path to SSL certificate file

### Logging
- Logs are configured in `main.py`
- Log level: INFO (can be changed via environment variable)
- Watchfiles logs are suppressed in development mode

## Production Deployment

See `Dockerfile` for production deployment configuration. The Docker image uses Python 3.12-slim.

## Notes

- The backend uses a microservices-oriented structure but currently runs as a monolithic application
- All API endpoints are accessible via HTTP - no direct file imports needed
- The frontend communicates with the backend through REST API endpoints
- Internal file structure changes do not affect API endpoints

