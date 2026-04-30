# API Gateway

API Gateway for routing requests to Lexie microservices.

## Overview

The API Gateway provides a single entry point for all microservices, routing requests to the appropriate service and aggregating health checks. It runs on port 8000 and proxies requests to individual microservices.

## Features

- Single entry point for all microservices
- Request routing and proxying
- Health check aggregation
- Streaming response support
- Service discovery and availability checking
- CORS handling

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- All microservices should be running or accessible

## Environment Variables

Create a `.env` file in this directory (see `.env.example` for template):

```env
ENVIRONMENT=development
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000

# Service URLs (defaults to localhost, override for Docker/cloud)
CHAT_SERVICE_URL=http://localhost:8001
EDIT_SERVICE_URL=http://localhost:8002
TEXT_CALCULATION_SERVICE_URL=http://localhost:8003
DOCUMENT_PROCESSING_SERVICE_URL=http://localhost:8004
RAG_SERVICE_URL=http://localhost:8005
IPOS_SERVICE_URL=http://localhost:8006
```

### Optional Variables

- `ENVIRONMENT` - Set to `development` or `production` (default: `production`)
- `ALLOWED_ORIGINS` - Comma-separated list of allowed CORS origins
- Service URL variables - Override default service URLs for different environments

## Local Development

### Option 1: Run with Python directly

1. **Install dependencies:**
   ```bash
   cd backend/gateway
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Ensure all microservices are running** on their respective ports

4. **Run the gateway:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Verify it's running:**
   ```bash
   curl http://localhost:8000/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd backend/gateway
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start all services (gateway + microservices):**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8000/api/health
   ```

4. **Stop all services:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Gateway health and aggregated service health status

### Proxied Endpoints

All endpoints from individual services are available through the gateway:

#### Chat Service
- `POST /chat-lexie` - Chat with Lexie AI

#### Edit Service
- `POST /edit-lexie` - Edit text with Lexie AI
- `POST /refine-prompt` - Refine user prompts
- `POST /process-markdown` - Process markdown text

#### Text Calculation Service
- `POST /calculate-text-changes` - Calculate text differences

#### Document Processing Service
- `POST /extract-markdown` - Extract markdown from documents

#### RAG Service
- `POST /get-top-k` - Get top K contexts
- `POST /local-file-upload` - Upload files to RAG
- `POST /remove-from-rag` - Remove files from RAG
- `GET /corpus-files` - List corpus files

#### IPOS Service
- `POST /api/direct-matching` - Direct matching
- `POST /api/similarity` - Similarity matching
- `POST /api/custom_draft` - Custom draft generation
- `POST /api/specs-extraction` - Extract specifications

## Testing the Gateway

### 1. Health Check
```bash
curl http://localhost:8000/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "gateway",
  "services": {
    "chat": {
      "available": true,
      "url": "http://localhost:8001"
    },
    "edit": {
      "available": true,
      "url": "http://localhost:8002"
    },
    ...
  }
}
```

### 2. Proxy Request
```bash
curl -X POST http://localhost:8000/chat-lexie \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello"}],
    "model": "gemini-2.0-flash-exp"
  }'
```

## Port

The gateway runs on port **8000** by default.

## Service Architecture

```
Client Request
    ↓
API Gateway (Port 8000)
    ↓
    ├──→ Chat Service (Port 8001)
    ├──→ Edit Service (Port 8002)
    ├──→ Text Calculation Service (Port 8003)
    ├──→ Document Processing Service (Port 8004)
    ├──→ RAG Service (Port 8005)
    └──→ IPOS Service (Port 8006)
```

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f api-gateway`
- Azure: Container Apps logs in Azure Portal

## Deployment

The gateway can be deployed independently or alongside all microservices. In production, you may want to:

1. Use environment variables to point to production service URLs
2. Configure load balancing for high availability
3. Set up service discovery (e.g., Kubernetes services, Consul, etc.)
4. Add authentication/authorization middleware
5. Implement rate limiting and request throttling

