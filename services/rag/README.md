# RAG Service

Standalone microservice for Retrieval-Augmented Generation (RAG) functionality.

## Overview

The RAG service provides document upload, retrieval, and context extraction capabilities using Google Cloud Vertex AI RAG. It runs independently from the main backend monolith.

## Features

- Upload files to RAG corpus
- Remove files from RAG corpus
- Retrieve top K contexts from corpus
- List all files in corpus
- Google Cloud Vertex AI RAG integration

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- Google Cloud credentials (for Vertex AI RAG)
- RAG corpus configured in Google Cloud

## Environment Variables

Create a `.env` file in this directory (see `.env.example` for template):

```env
GOOGLE_CLOUD_PROJECT=your-project-id
# Set in .env only (e.g. us-central1)
GOOGLE_CLOUD_LOCATION=us-central1
CORPUS_NAME=your-corpus-name
RAG_ENABLED=true
ENVIRONMENT=development
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000
```

### Required Variables

- `GOOGLE_CLOUD_PROJECT` - Your Google Cloud project ID
- `GOOGLE_CLOUD_LOCATION` - Google Cloud region; set in .env only (e.g., us-central1)
- `CORPUS_NAME` - Name of your RAG corpus in Google Cloud
- `RAG_ENABLED` - Set to "true" to enable RAG functionality

### Optional Variables

- `ENVIRONMENT` - Set to `development` or `production` (default: `production`)
- `ALLOWED_ORIGINS` - Comma-separated list of allowed CORS origins

## Local Development

### Option 1: Run with Python directly

1. **Install dependencies:**
   ```bash
   cd services/rag
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8005 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8005/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/rag
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8005/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /local-file-upload` - Upload file to RAG corpus
- `POST /remove-from-rag` - Remove file from RAG corpus
- `POST /get-top-k` - Get top K contexts from corpus
- `GET /corpus-files` - List all files in corpus

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8005/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "rag",
  "services": {
    "google_cloud": true,
    "rag_enabled": true,
    "startup_complete": true
  }
}
```

### 2. Upload File
```bash
curl -X POST http://localhost:8005/local-file-upload \
  -F "file=@document.pdf"
```

### 3. Get Top K Contexts
```bash
curl -X POST http://localhost:8005/get-top-k \
  -H "Content-Type: application/json" \
  -d '{
    "doc_ids": ["file-id-1", "file-id-2"],
    "rag_query": "What is the main topic?",
    "k": 5
  }'
```

### 4. List Corpus Files
```bash
curl http://localhost:8005/corpus-files
```

### 5. Remove File
```bash
curl -X POST http://localhost:8005/remove-from-rag \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "file-id-to-remove"
  }'
```

## Port

The service runs on port **8005** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f rag-service`
- Azure: Container Apps logs in Azure Portal



