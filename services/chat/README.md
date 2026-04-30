# Chat Service

Standalone microservice for chat functionality with Lexie AI.

## Overview

The Chat service provides AI-powered chat capabilities using Google's Vertex AI. It runs independently from the main backend monolith.

## Features

- Chat with Lexie AI using Vertex AI
- Streaming and non-streaming response support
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
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000 and others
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
   cd services/chat
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8001 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8001/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/chat
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8001/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /chat-lexie` - Chat with Lexie AI (streaming supported)

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8001/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "chat",
  "services": {
    "vertexai_available": true,
    "startup_complete": true
  }
}
```

### 2. Chat Request
```bash
curl -X POST http://localhost:8001/chat-lexie \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "model": "gemini-2.0-flash-exp",
    "domain_use_case": "general"
  }'
```

## Port

The service runs on port **8001** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f chat-service`
- Azure: Container Apps logs in Azure Portal



