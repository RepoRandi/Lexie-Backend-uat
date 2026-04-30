# IPOS Service Testing Guide

## Quick Start

### Option 1: PowerShell Script (Recommended)

```powershell
cd backend/services/ipos
.\test-endpoints.ps1
```

### Option 2: Batch Script (Windows CMD)

```cmd
cd backend\services\ipos
test-endpoints.bat
```

### Option 3: Manual Testing

See commands below.

## Prerequisites

1. **Service must be running:**
   ```bash
   docker-compose up
   # OR
   uvicorn main:app --port 8006
   ```

2. **Environment set to production:**
   ```env
   ENVIRONMENT=production
   SUPABASE_URL=your-url
   SUPABASE_SERVICE_KEY=your-key
   GEMINI_API_KEY=your-key
   ```

## Manual Test Commands

### 1. Health Check
```cmd
curl http://localhost:8006/api/health
```

**Expected:** JSON with service status and IPOS details showing loaded specs

### 2. Root Endpoint
```cmd
curl http://localhost:8006/
```

**Expected:** Basic service information

### 3. Preapproved Specs Status
```cmd
curl http://localhost:8006/api/preapproved-specs-status
```

**Expected:** 
```json
{
  "status": "loaded",
  "total_specifications": 2300,
  "counts": {
    "IPOS": 1000,
    "MY": 500,
    "WIPO": 800
  }
}
```

### 4. Reload Preapproved Specs
```cmd
curl -X POST http://localhost:8006/api/reload-preapproved-specs
```

**Expected:** Status message with counts of reloaded specs

### 5. Specs Extraction
```cmd
curl -X POST http://localhost:8006/api/specs-extraction -H "Content-Type: application/json" -d "{\"content\": \"I would like to register trademarks for: 1. Jewelry 2. Watches 3. Software\"}"
```

**Expected:** Extracted specifications list

### 6. Direct Matching
```cmd
curl -X POST http://localhost:8006/api/direct-matching -H "Content-Type: application/json" -d "{\"all_specs\": [\"jewelry\", \"watches\", \"software\"], \"database\": \"IPOS\"}"
```

**Expected:** 
```json
{
  "grouped_specs": {
    "14": ["jewelry", "watches"],
    "9": ["software"]
  },
  "specs": ["items not found"]
}
```

### 7. Similarity Search (TF-IDF - Fast)
```cmd
curl -X POST http://localhost:8006/api/similarity -H "Content-Type: application/json" -d "{\"not_approved\": [\"smartphone accessories\", \"mobile phone cases\"], \"database\": \"IPOS\", \"use_huggingface\": false}"
```

**Expected:** Similar specifications with matches

### 8. Similarity Search (HuggingFace - Slower, More Accurate)
```cmd
curl -X POST http://localhost:8006/api/similarity -H "Content-Type: application/json" -d "{\"not_approved\": [\"smartphone accessories\"], \"database\": \"IPOS\", \"use_huggingface\": true}"
```

**Expected:** Similar specifications (may take 30-60 seconds on first request while computing embeddings)

### 9. Custom Draft
```cmd
curl -X POST http://localhost:8006/api/custom_draft -H "Content-Type: application/json" -d "{\"user_input\": [\"AI-powered software\", \"blockchain technology\"], \"database\": \"IPOS\"}"
```

**Expected:** Generated draft specifications

### 10. Development Endpoints (Only in Development Mode)

#### Keys Chunk
```cmd
curl "http://localhost:8006/api/preapproved/keys-chunk?database=IPOS&offset=0&limit=10"
```

#### By Keys
```cmd
curl -X POST http://localhost:8006/api/preapproved/by-keys -H "Content-Type: application/json" -d "{\"database\": \"IPOS\", \"keys\": [\"jewelry\", \"watches\"]}"
```

#### Inject (Development Only)
```cmd
curl -X POST http://localhost:8006/api/preapproved/inject -H "Content-Type: application/json" -d "{\"database\": \"IPOS\", \"entries\": [{\"desc\": \"test item\", \"class_no\": 14}], \"reset\": false}"
```

## Testing Workflow

1. **Start the service:**
   ```bash
   docker-compose up
   ```

2. **Wait for startup** (check logs for "IPOS Service startup completed")

3. **Run health check:**
   ```cmd
   curl http://localhost:8006/api/health
   ```
   - Verify `startup_complete: true`
   - Verify `ipos_details.all_specs_total > 0`

4. **Run the test script:**
   ```powershell
   .\test-endpoints.ps1
   ```

5. **Check results:**
   - All tests should pass
   - Specs should be loaded
   - Similarity search should work (may be slow on first request)

## Troubleshooting

### Service not responding
- Check if service is running: `docker-compose ps`
- Check logs: `docker-compose logs ipos-service`
- Verify port 8006 is not in use

### Specs showing as empty
- Check `ENVIRONMENT=production` in `.env`
- Verify Supabase credentials are correct
- Check logs for Supabase connection errors
- Try reload endpoint: `POST /api/reload-preapproved-specs`

### Similarity search fails
- First request may take 30-60 seconds (computing embeddings)
- Check if specs are loaded first
- Verify HuggingFace model can be downloaded
- Check logs for errors

### CORS errors
- Verify `ALLOWED_ORIGINS` includes your frontend URL
- Check CORS configuration in logs

## Expected Response Times

- Health check: < 100ms
- Direct matching: < 500ms
- Similarity (TF-IDF): < 2s
- Similarity (HuggingFace, first request): 30-60s (computing embeddings)
- Similarity (HuggingFace, cached): < 5s
- Custom draft: 5-15s (calls Gemini API)

## Next Steps

After testing locally:
1. Verify all endpoints work
2. Check that embeddings are being cached (check `.cache` folder)
3. Test with different databases (IPOS, MY, WIPO)
4. Test error cases (invalid input, missing fields)

