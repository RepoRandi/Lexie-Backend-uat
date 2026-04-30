# Edit Service

Standalone microservice for text editing functionality with Lexie AI.

## Overview

The Edit service provides AI-powered text editing capabilities using Google's Vertex AI. It runs independently from the main backend monolith.

## Features

- Edit text with Lexie AI using Vertex AI
- Streaming and non-streaming response support
- Prompt refinement using Gemini 2.5 Pro
- Markdown processing and detection
- Support for multiple AI models
- Domain-specific use case handling

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- Google Cloud credentials (for Vertex AI)

## Environment Variables

Create a `.env` file in this directory (see `.env.example` for template):

```env
GOOGLE_CLOUD_PROJECT=your-project-id
# Set in .env only (e.g. us-central1)
GOOGLE_CLOUD_LOCATION=us-central1
GOOGLE_GENAI_USE_VERTEXAI=true
ENVIRONMENT=development
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000
```

### Required Variables

- `GOOGLE_CLOUD_PROJECT` - Your Google Cloud project ID
- `GOOGLE_CLOUD_LOCATION` - Google Cloud region; set in .env only (e.g., us-central1)
- `GOOGLE_GENAI_USE_VERTEXAI` - Set to "true" to use Vertex AI

### Optional Variables

- `ENVIRONMENT` - Set to `development` or `production` (default: `production`)
- `ALLOWED_ORIGINS` - Comma-separated list of allowed CORS origins

## Local Development

### Option 1: Run with Python directly

1. **Install dependencies:**
   ```bash
   cd services/edit
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8002 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8002/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/edit
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8002/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /edit-lexie` - Edit text with Lexie AI (streaming supported)
- `POST /refine-prompt` - Refine user prompts using Gemini 2.5 Pro
- `POST /process-markdown` - Process markdown text

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8002/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "edit",
  "services": {
    "vertexai_available": true,
    "markdown_available": true,
    "startup_complete": true
  }
}
```

### 2. Edit Request
```bash
curl -X POST http://localhost:8002/edit-lexie \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Rewrite this text to be more professional",
    "model": "gemini-2.0-flash-exp",
    "domain_use_case": "general"
  }'
```

### 3. Refine Prompt
```bash
curl -X POST http://localhost:8002/refine-prompt \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "make this better"
  }'
```

### 4. Process Markdown
```bash
curl -X POST http://localhost:8002/process-markdown \
  -H "Content-Type: application/json" \
  -d '{
    "text": "# Hello World\nThis is **bold** text",
    "output_format": "text"
  }'
```

## Port

The service runs on port **8002** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f edit-service`
- Azure: Container Apps logs in Azure Portal



