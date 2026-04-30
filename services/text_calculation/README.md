# Text Calculation Service

Standalone microservice for calculating text changes and differences.

## Overview

The Text Calculation service provides text diff calculation capabilities using the diff-match-patch algorithm. It runs independently from the main backend monolith.

## Features

- Calculate text differences between original and processed text
- Text normalization and cleaning
- Tag stripping from AI-processed text
- Diff splitting and chunking for Word API compliance (254-char limit)

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)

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
   cd services/text_calculation
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8003 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8003/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/text_calculation
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8003/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /calculate-text-changes` - Calculate text differences

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8003/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "text_calculation",
  "services": {
    "calculator_available": true,
    "startup_complete": true
  }
}
```

### 2. Calculate Text Changes
```bash
curl -X POST http://localhost:8003/calculate-text-changes \
  -H "Content-Type: application/json" \
  -d '{
    "original_text": "Hello world",
    "processed_text": "Hello beautiful world",
    "run_boundaries": null
  }'
```

## Port

The service runs on port **8003** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f text-calculation-service`
- Azure: Container Apps logs in Azure Portal



