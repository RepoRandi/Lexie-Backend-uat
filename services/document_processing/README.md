# Document Processing Service

Standalone microservice for document processing and markdown extraction.

## Overview

The Document Processing service provides document extraction capabilities using Azure Document Intelligence. It runs independently from the main backend monolith.

## Features

- Extract markdown from various document formats
- Support for PDF, DOCX, PPTX, TXT, and EML files
- Azure Document Intelligence integration

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- Azure Document Intelligence credentials

## Environment Variables

Create a `.env` file in this directory (see `.env.example` for template):

```env
ENVIRONMENT=development
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000
```

### Optional Variables

- `ENVIRONMENT` - Set to `development` or `production` (default: `production`)
- `ALLOWED_ORIGINS` - Comma-separated list of allowed CORS origins

## Local Development

### Option 1: Run with Python directly

1. **Install dependencies:**
   ```bash
   cd services/document_processing
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8004 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8004/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/document_processing
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8004/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /extract-markdown` - Extract markdown from uploaded file

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8004/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "document_processing",
  "services": {
    "helper_available": true,
    "startup_complete": true
  }
}
```

### 2. Extract Markdown
```bash
curl -X POST http://localhost:8004/extract-markdown \
  -F "file=@document.pdf"
```

## Port

The service runs on port **8004** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f document-processing-service`
- Azure: Container Apps logs in Azure Portal



