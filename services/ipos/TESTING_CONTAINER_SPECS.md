# Testing Preapproved Specs in Container

## Minimal Environment Variables Required

To test if preapproved specs are retrieved within the container, you only need **2 environment variables**:

1. `SUPABASE_URL` - Your Supabase project URL
2. `SUPABASE_SERVICE_KEY` - Your Supabase service role key

The container will automatically:
- Detect it's running in a container
- Default `ENVIRONMENT=development` (from docker-compose.yml)
- Default `LOAD_SPECS_IN_DEV=true` (for containers)
- Load specs from Supabase on startup

## Step-by-Step Testing Instructions

### Step 1: Navigate to the IPOS service directory
```bash
cd backend/services/ipos
```

### Step 2: Create a `.env` file (if it doesn't exist)
```bash
# Create .env file
touch .env
```

### Step 3: Add only the required environment variables
Open `.env` and add:
```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-service-role-key-here
```

**Note:** You can get these from your Supabase project dashboard:
- Dashboard → Settings → API → Project URL (for SUPABASE_URL)
- Dashboard → Settings → API → Service Role Key (for SUPABASE_SERVICE_KEY)

### Step 4: Build and start the container
```bash
docker compose up --build -d
```

### Step 5: Check the container logs
```bash
docker compose logs -f ipos-service
```

**What to look for:**
- ✅ `"Containerized development: Loading specs from Supabase on startup"`
- ✅ `"Preapproved specifications loaded successfully: X total specs"`
- ✅ `"IPOS: X specs"`, `"MY: X specs"`, `"WIPO: X specs"`

### Step 6: Verify specs are loaded (Health Check)
```bash
curl http://localhost:8006/api/health
```

**Expected response:**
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

### Step 7: Check specs status endpoint
```bash
curl http://localhost:8006/api/preapproved-specs-status
```

**Expected response:**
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

### Step 8: Test direct matching (verify specs are working)
```bash
curl -X POST http://localhost:8006/api/direct-matching \
  -H "Content-Type: application/json" \
  -d '{
    "all_specs": ["jewelry", "watches"],
    "database": "IPOS"
  }'
```

**Expected:** Should return matched specs grouped by class number.

## Troubleshooting

### If specs show as 0:
1. **Check Supabase credentials:**
   ```bash
   docker compose logs ipos-service | grep -i supabase
   ```
   Look for: `"Supabase client initialized successfully"`

2. **Verify environment variables are loaded:**
   ```bash
   docker compose exec ipos-service env | grep SUPABASE
   ```

3. **Check for connection errors:**
   ```bash
   docker compose logs ipos-service | grep -i error
   ```

### If container won't start:
- Verify `.env` file is in `backend/services/ipos/` directory
- Check that environment variables don't have quotes around values
- Ensure Supabase URL and key are correct

### To view real-time logs:
```bash
docker compose logs -f ipos-service
```

### To stop the container:
```bash
docker compose down
```

## Alternative: Test with PowerShell (Windows)

If you're on Windows, you can use PowerShell:

```powershell
# Navigate to service directory
cd backend\services\ipos

# Check health
Invoke-RestMethod -Uri "http://localhost:8006/api/health" | ConvertTo-Json

# Check specs status
Invoke-RestMethod -Uri "http://localhost:8006/api/preapproved-specs-status" | ConvertTo-Json
```

## Summary

**Minimum required:** 2 env variables (`SUPABASE_URL`, `SUPABASE_SERVICE_KEY`)

**Container behaviour:**
- Automatically detects container environment
- Loads specs on startup by default
- No IndexedDB dependency needed

**Verification:**
- Check logs for "Preapproved specifications loaded successfully"
- Use `/api/health` endpoint to see loaded counts
- Use `/api/preapproved-specs-status` for detailed status

