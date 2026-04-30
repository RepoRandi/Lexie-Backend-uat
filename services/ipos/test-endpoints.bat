@echo off
REM IPOS Service Endpoint Test Script (Batch version for Windows CMD)
REM This is a simpler version - PowerShell script is recommended

set BASE_URL=http://localhost:8006

echo ========================================
echo IPOS Service Endpoint Tests
echo ========================================
echo.

echo Testing: Root Endpoint
curl -s %BASE_URL%/ | echo.
echo.

echo Testing: Health Check
curl -s %BASE_URL%/api/health | echo.
echo.

echo Testing: Preapproved Specs Status
curl -s %BASE_URL%/api/preapproved-specs-status | echo.
echo.

echo Testing: Reload Preapproved Specs
curl -s -X POST %BASE_URL%/api/reload-preapproved-specs -H "Content-Type: application/json" | echo.
echo.

timeout /t 3 /nobreak >nul

echo Testing: Preapproved Specs Status (After Reload)
curl -s %BASE_URL%/api/preapproved-specs-status | echo.
echo.

echo Testing: Specs Extraction
curl -s -X POST %BASE_URL%/api/specs-extraction -H "Content-Type: application/json" -d "{\"content\": \"I would like to register trademarks for: 1. Jewelry 2. Watches\"}" | echo.
echo.

echo Testing: Direct Matching
curl -s -X POST %BASE_URL%/api/direct-matching -H "Content-Type: application/json" -d "{\"all_specs\": [\"jewelry\", \"watches\"], \"database\": \"IPOS\"}" | echo.
echo.

echo Testing: Similarity Search (TF-IDF)
curl -s -X POST %BASE_URL%/api/similarity -H "Content-Type: application/json" -d "{\"not_approved\": [\"smartphone accessories\"], \"database\": \"IPOS\", \"use_huggingface\": false}" | echo.
echo.

echo Testing: Similarity Search (HuggingFace) - This may take 30-60 seconds...
curl -s -X POST %BASE_URL%/api/similarity -H "Content-Type: application/json" -d "{\"not_approved\": [\"smartphone accessories\"], \"database\": \"IPOS\", \"use_huggingface\": true}" | echo.
echo.

echo Testing: Custom Draft
curl -s -X POST %BASE_URL%/api/custom_draft -H "Content-Type: application/json" -d "{\"user_input\": [\"AI-powered software\"], \"database\": \"IPOS\"}" | echo.
echo.

echo ========================================
echo Tests Complete
echo ========================================
echo.
echo Note: For better output formatting, use test-endpoints.ps1 (PowerShell)
pause

