# IPOS Service Endpoint Test Script
# Tests all IPOS service endpoints

$baseUrl = "http://localhost:8006"
$testResults = @()

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "IPOS Service Endpoint Tests" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Helper function to test endpoints
function Test-Endpoint {
    param(
        [string]$Name,
        [string]$Method,
        [string]$Endpoint,
        [object]$Body = $null,
        [string]$ExpectedStatus = "200"
    )
    
    Write-Host "Testing: $Name" -ForegroundColor Yellow
    Write-Host "  $Method $Endpoint" -ForegroundColor Gray
    
    try {
        $headers = @{
            "Content-Type" = "application/json"
        }
        
        if ($Body) {
            $jsonBody = $Body | ConvertTo-Json -Depth 10
            $response = Invoke-RestMethod -Uri "$baseUrl$Endpoint" -Method $Method -Headers $headers -Body $jsonBody
        } else {
            $response = Invoke-RestMethod -Uri "$baseUrl$Endpoint" -Method $Method -Headers $headers
        }
        
        $status = "✅ PASS"
        $result = @{
            Name = $Name
            Status = $status
            Response = $response
        }
        
        Write-Host "  $status" -ForegroundColor Green
        if ($response) {
            $responseJson = $response | ConvertTo-Json -Depth 5 -Compress
            Write-Host "  Response: $responseJson" -ForegroundColor DarkGray
        }
        Write-Host ""
        
        return $result
    }
    catch {
        $status = "❌ FAIL"
        $errorMsg = $_.Exception.Message
        $result = @{
            Name = $Name
            Status = $status
            Error = $errorMsg
        }
        
        Write-Host "  $status" -ForegroundColor Red
        Write-Host "  Error: $errorMsg" -ForegroundColor Red
        Write-Host ""
        
        return $result
    }
}

# Test 1: Root endpoint
$testResults += Test-Endpoint -Name "Root Endpoint" -Method "GET" -Endpoint "/"

# Test 2: Health check
$testResults += Test-Endpoint -Name "Health Check" -Method "GET" -Endpoint "/api/health"

# Test 3: Preapproved specs status
$testResults += Test-Endpoint -Name "Preapproved Specs Status" -Method "GET" -Endpoint "/api/preapproved-specs-status"

# Test 4: Reload preapproved specs (if needed)
Write-Host "Testing: Reload Preapproved Specs" -ForegroundColor Yellow
Write-Host "  POST /api/reload-preapproved-specs" -ForegroundColor Gray
try {
    $response = Invoke-RestMethod -Uri "$baseUrl/api/reload-preapproved-specs" -Method POST -Headers @{"Content-Type" = "application/json"}
    Write-Host "  ✅ PASS" -ForegroundColor Green
    Write-Host "  Response: $($response | ConvertTo-Json -Depth 3 -Compress)" -ForegroundColor DarkGray
    Write-Host ""
    $testResults += @{Name = "Reload Preapproved Specs"; Status = "✅ PASS"; Response = $response}
} catch {
    Write-Host "  ❌ FAIL" -ForegroundColor Red
    Write-Host "  Error: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host ""
    $testResults += @{Name = "Reload Preapproved Specs"; Status = "❌ FAIL"; Error = $_.Exception.Message}
}

# Wait a bit for reload to complete
Start-Sleep -Seconds 2

# Test 5: Check status again after reload
$testResults += Test-Endpoint -Name "Preapproved Specs Status (After Reload)" -Method "GET" -Endpoint "/api/preapproved-specs-status"

# Test 6: Specs extraction
$testResults += Test-Endpoint -Name "Specs Extraction" -Method "POST" -Endpoint "/api/specs-extraction" -Body @{
    content = "I would like to register trademarks for: 1. Jewelry 2. Watches 3. Software applications"
}

# Test 7: Direct matching
$testResults += Test-Endpoint -Name "Direct Matching" -Method "POST" -Endpoint "/api/direct-matching" -Body @{
    all_specs = @("jewelry", "watches", "software")
    database = "IPOS"
}

# Test 8: Similarity (TF-IDF)
$testResults += Test-Endpoint -Name "Similarity Search (TF-IDF)" -Method "POST" -Endpoint "/api/similarity" -Body @{
    not_approved = @("smartphone accessories", "mobile phone cases")
    database = "IPOS"
    use_huggingface = $false
}

# Test 9: Similarity (HuggingFace) - may take longer
Write-Host "Testing: Similarity Search (HuggingFace)" -ForegroundColor Yellow
Write-Host "  POST /api/similarity (this may take 30-60 seconds for first request)" -ForegroundColor Gray
try {
    $body = @{
        not_approved = @("smartphone accessories")
        database = "IPOS"
        use_huggingface = $true
    } | ConvertTo-Json -Depth 10
    
    $response = Invoke-RestMethod -Uri "$baseUrl/api/similarity" -Method POST -Headers @{"Content-Type" = "application/json"} -Body $body
    Write-Host "  ✅ PASS" -ForegroundColor Green
    Write-Host "  Response: $($response | ConvertTo-Json -Depth 3 -Compress)" -ForegroundColor DarkGray
    Write-Host ""
    $testResults += @{Name = "Similarity Search (HuggingFace)"; Status = "✅ PASS"; Response = $response}
} catch {
    Write-Host "  ❌ FAIL" -ForegroundColor Red
    Write-Host "  Error: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host ""
    $testResults += @{Name = "Similarity Search (HuggingFace)"; Status = "❌ FAIL"; Error = $_.Exception.Message}
}

# Test 10: Custom draft
$testResults += Test-Endpoint -Name "Custom Draft" -Method "POST" -Endpoint "/api/custom_draft" -Body @{
    user_input = @("AI-powered software")
    database = "IPOS"
}

# Test 11: Development endpoints (only if ENVIRONMENT=development)
Write-Host "Testing: Development Endpoints (may be disabled in production)" -ForegroundColor Yellow
Write-Host ""

# Test 11a: Keys chunk
try {
    $response = Invoke-RestMethod -Uri "$baseUrl/api/preapproved/keys-chunk?database=IPOS&offset=0&limit=10" -Method GET
    Write-Host "  ✅ Keys Chunk: PASS" -ForegroundColor Green
    $testResults += @{Name = "Keys Chunk (Dev)"; Status = "✅ PASS"; Response = $response}
} catch {
    Write-Host "  ⚠️  Keys Chunk: $($_.Exception.Message)" -ForegroundColor Yellow
    $testResults += @{Name = "Keys Chunk (Dev)"; Status = "⚠️ SKIP"; Error = $_.Exception.Message}
}

# Test 11b: By keys
try {
    $body = @{
        database = "IPOS"
        keys = @("jewelry", "watches")
    } | ConvertTo-Json
    
    $response = Invoke-RestMethod -Uri "$baseUrl/api/preapproved/by-keys" -Method POST -Headers @{"Content-Type" = "application/json"} -Body $body
    Write-Host "  ✅ By Keys: PASS" -ForegroundColor Green
    $testResults += @{Name = "By Keys (Dev)"; Status = "✅ PASS"; Response = $response}
} catch {
    Write-Host "  ⚠️  By Keys: $($_.Exception.Message)" -ForegroundColor Yellow
    $testResults += @{Name = "By Keys (Dev)"; Status = "⚠️ SKIP"; Error = $_.Exception.Message}
}

# Summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Test Summary" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$passed = ($testResults | Where-Object { $_.Status -eq "✅ PASS" }).Count
$failed = ($testResults | Where-Object { $_.Status -eq "❌ FAIL" }).Count
$skipped = ($testResults | Where-Object { $_.Status -eq "⚠️ SKIP" }).Count
$total = $testResults.Count

Write-Host "Total Tests: $total" -ForegroundColor White
Write-Host "Passed: $passed" -ForegroundColor Green
Write-Host "Failed: $failed" -ForegroundColor $(if ($failed -gt 0) { "Red" } else { "Green" })
Write-Host "Skipped: $skipped" -ForegroundColor Yellow
Write-Host ""

if ($failed -eq 0) {
    Write-Host "🎉 All tests passed!" -ForegroundColor Green
} else {
    Write-Host "⚠️  Some tests failed. Check the output above for details." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Detailed Results:" -ForegroundColor Cyan
foreach ($test in $testResults) {
    $color = switch ($test.Status) {
        "✅ PASS" { "Green" }
        "❌ FAIL" { "Red" }
        "⚠️ SKIP" { "Yellow" }
        default { "White" }
    }
    Write-Host "  $($test.Status) - $($test.Name)" -ForegroundColor $color
}

