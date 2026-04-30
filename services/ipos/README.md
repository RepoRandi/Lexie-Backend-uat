# IPOS Service

Standalone microservice for IPOS (Intellectual Property Office of Singapore) classification functionality.

## Overview

The IPOS service provides trademark specification classification, matching, and drafting capabilities. It runs independently from the main backend monolith.

## Features

- Direct matching of specifications against preapproved database
- Similarity search using TF-IDF or HuggingFace embeddings
- Custom draft generation using Gemini AI
- Specification extraction from email content
- Development helpers for IndexedDB sync

## Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- Supabase credentials
- Gemini API key

## Environment Variables

Create a `.env` file in this directory (see `.env.example` for template):

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-supabase-service-key
GEMINI_API_KEY=your-gemini-api-key
ENVIRONMENT=development
LOAD_SPECS_IN_DEV=true
ALLOWED_ORIGINS=http://localhost:3000,https://localhost:3000
```

### Required Variables

- `SUPABASE_URL` - Your Supabase project URL
- `SUPABASE_SERVICE_KEY` - Supabase service role key
- `GEMINI_API_KEY` - Google Gemini API key

### Optional Variables

- `ENVIRONMENT` - Set to `development` or `production` (default: `production`)
  - In `development` mode, specs are not loaded on startup by default (frontend injects via API)
  - In `production` mode, specs are always loaded from Supabase on startup
- `LOAD_SPECS_IN_DEV` - Set to `true` to load specs from Supabase in development mode (default: `true` in docker-compose)
  - When `true`, specs load on startup even in development mode
  - When `false`, development mode skips startup load (expects frontend injection)
- `ALLOWED_ORIGINS` - Comma-separated list of allowed CORS origins

## Local Development

### Option 1: Run with Python directly

1. **Install dependencies:**
   ```bash
   cd services/ipos
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Run the service:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8006 --reload
   ```

4. **Verify it's running:**
   ```bash
   curl http://localhost:8006/api/health
   ```

### Option 2: Run with Docker Compose

1. **Set up environment variables:**
   ```bash
   cd services/ipos
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Start the service:**
   ```bash
   docker-compose up --build
   ```

3. **Verify it's running:**
   ```bash
   curl http://localhost:8006/api/health
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

## API Endpoints

### Health Check
- `GET /api/health` - Service health and status

### Core Endpoints
- `POST /api/specs-extraction` - Extract specifications from email content
- `POST /api/direct-matching` - Direct matching against preapproved specs
- `POST /api/similarity` - Find similar specifications
- `POST /api/custom_draft` - Generate custom drafts for specifications
- `POST /api/reload-preapproved-specs` - Reload specs from database
- `GET /api/preapproved-specs-status` - Get current specs status

### Development Endpoints (only in development mode)
- `GET /api/preapproved/keys-chunk` - Get chunk of keys for IndexedDB sync
- `POST /api/preapproved/by-keys` - Get entries by keys
- `POST /api/preapproved/inject` - Inject specs into memory

## Testing the Service

### 1. Health Check
```bash
curl http://localhost:8006/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "ipos",
  "services": {
    "supabase": true,
    "startup_complete": true
  },
  "ipos_details": {
    "sg_specs_loaded": 1000,
    "my_specs_loaded": 500,
    "wipo_specs_loaded": 800,
    "all_specs_total": 2300
  }
}
```

### 2. Direct Matching
```bash
curl -X POST http://localhost:8006/api/direct-matching \
  -H "Content-Type: application/json" \
  -d '{
    "all_specs": ["jewelry", "watches"],
    "database": "IPOS"
  }'
```

### 3. Similarity Search
```bash
curl -X POST http://localhost:8006/api/similarity \
  -H "Content-Type: application/json" \
  -d '{
    "not_approved": ["smartphone accessories"],
    "database": "IPOS",
    "use_huggingface": true
  }'
```

### 4. Custom Draft
```bash
curl -X POST http://localhost:8006/api/custom_draft \
  -H "Content-Type: application/json" \
  -d '{
    "user_input": ["AI-powered software"],
    "database": "IPOS"
  }'
```

## Docker Build

Build the Docker image manually:

```bash
docker build -t ipos-service:latest .
```

Run the container:

```bash
docker run -p 8006:8006 \
  -e SUPABASE_URL=your-url \
  -e SUPABASE_SERVICE_KEY=your-key \
  -e GEMINI_API_KEY=your-key \
  -e ENVIRONMENT=development \
  ipos-service:latest
```

## Deployment to Azure Container Apps

1. **Build and push to Azure Container Registry:**
   ```bash
   az acr build --registry <your-registry> --image ipos-service:latest .
   ```

2. **Create Container App (if not exists):**
   ```bash
   az containerapp create \
     --name ipos-service \
     --resource-group <your-rg> \
     --image <your-registry>.azurecr.io/ipos-service:latest \
     --target-port 8006 \
     --ingress external \
     --env-vars \
       SUPABASE_URL=your-url \
       SUPABASE_SERVICE_KEY=your-key \
       GEMINI_API_KEY=your-key \
       ENVIRONMENT=production
   ```

3. **Update Container App:**
   ```bash
   az containerapp update \
     --name ipos-service \
     --resource-group <your-rg> \
     --image <your-registry>.azurecr.io/ipos-service:latest
   ```

## CI/CD

GitHub Actions workflow is configured at `.github/workflows/deploy-ipos-service.yml`. It automatically:
- Builds Docker image on push to `main` or `uat` branches
- Pushes to Azure Container Registry
- Deploys to Azure Container Apps

## Troubleshooting

### Service won't start
- Check that all required environment variables are set
- Verify Supabase credentials are correct
- Check logs: `docker-compose logs ipos-service`

### Health check fails
- Ensure Supabase connection is working
- Check that preapproved specs are loading correctly
- Review startup logs for errors

### Endpoints return 503
- Service may still be starting up (check startup logs)
- Verify Supabase connection
- Check that specs have been loaded

## Port

The service runs on port **8006** by default.

## Logging

Logs are output to stdout and can be viewed via:
- Docker: `docker-compose logs -f ipos-service`
- Azure: Container Apps logs in Azure Portal

