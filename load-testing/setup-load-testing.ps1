# =============================================================================
# Azure Load Testing - Setup & Run Script
# =============================================================================
# This script sets up and runs Azure Load Testing for the Lexie Backend.
#
# Prerequisites:
#   - Azure CLI installed (az command available)
#   - Azure CLI 'load' extension installed: az extension add --name load
#   - Logged in to Azure: az login
#
# Usage:
#   .\setup-load-testing.ps1 -Action <setup|run|results|cleanup>
#   .\setup-load-testing.ps1 -Action run -Profile smoke
#   .\setup-load-testing.ps1 -Action run -Profile stress
# =============================================================================

param(
    [Parameter(Mandatory=$true)]
    [ValidateSet("setup", "run", "results", "cleanup")]
    [string]$Action,

    [ValidateSet("smoke", "standard", "stress", "spike", "endurance", "capacity")]
    [string]$Profile = "standard",

    [string]$ResourceGroup = "lexie-rg-uat",
    [string]$LoadTestResource = "lexie-load-testing",
    [string]$TestId = "lexie-backend-load-test",
    [string]$Location = "southeastasia"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Load profiles
$Profiles = @{
    "smoke"     = @{ Threads = 2;   RampUp = 5;   Duration = 30   }
    "standard"  = @{ Threads = 10;  RampUp = 30;  Duration = 120  }
    "capacity"  = @{ Threads = 30;  RampUp = 300; Duration = 360  }
    "stress"    = @{ Threads = 50;  RampUp = 60;  Duration = 300  }
    "spike"     = @{ Threads = 100; RampUp = 10;  Duration = 180  }
    "endurance" = @{ Threads = 20;  RampUp = 60;  Duration = 1800 }
}

function Write-Step($message) {
    Write-Host "`n=== $message ===" -ForegroundColor Cyan
}

function Test-AzureCLI {
    try {
        $null = az account show 2>$null
        return $true
    } catch {
        Write-Host "ERROR: Not logged in to Azure. Run 'az login' first." -ForegroundColor Red
        return $false
    }
}

function Test-LoadExtension {
    $extensions = az extension list --query "[?name=='load'].name" -o tsv 2>$null
    if (-not $extensions) {
        Write-Host "Installing Azure Load Testing extension..." -ForegroundColor Yellow
        az extension add --name load
    }
    return $true
}

function Invoke-Setup {
    Write-Step "Verifying Azure CLI"
    if (-not (Test-AzureCLI)) { return }
    if (-not (Test-LoadExtension)) { return }

    Write-Step "Checking Load Testing Resource"
    $existing = az load show --name $LoadTestResource --resource-group $ResourceGroup 2>$null
    if ($existing) {
        Write-Host "Load Testing resource '$LoadTestResource' already exists." -ForegroundColor Green
    } else {
        Write-Host "Creating Load Testing resource '$LoadTestResource'..." -ForegroundColor Yellow
        az load create `
            --name $LoadTestResource `
            --resource-group $ResourceGroup `
            --location $Location
        Write-Host "Load Testing resource created." -ForegroundColor Green
    }

    Write-Step "Reading Azure AD credentials from .env"
    $envFile = Join-Path (Split-Path $ScriptDir -Parent) ".env"
    $tenantId = ""; $clientId = ""; $clientSecret = ""
    if (Test-Path $envFile) {
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^AZURE_TENANT_ID="?([^"]+)"?') { $tenantId = $Matches[1] }
            if ($_ -match '^AZURE_CLIENT_ID="?([^"]+)"?') { $clientId = $Matches[1] }
            if ($_ -match '^AZURE_CLIENT_SECRET="?([^"]+)"?') { $clientSecret = $Matches[1] }
        }
        Write-Host "Azure AD credentials loaded from .env" -ForegroundColor Green
    } else {
        Write-Host "WARNING: .env file not found at $envFile" -ForegroundColor Yellow
        Write-Host "MSAL token acquisition will fail without Azure AD credentials." -ForegroundColor Yellow
    }

    Write-Step "Creating Load Test"
    az load test create `
        --load-test-resource $LoadTestResource `
        --resource-group $ResourceGroup `
        --test-id $TestId `
        --display-name "Lexie Backend Load Test" `
        --description "Load test for Lexie Word Add-in Backend API" `
        --test-plan "$ScriptDir\lexie-load-test.jmx" `
        --engine-instances 1 `
        --env TARGET_HOST=wordaddinbackend-fbbfhpgwc0gbdpe6.southeastasia-01.azurewebsites.net `
              TARGET_PORT=443 `
              PROTOCOL=https `
              THREADS=10 `
              RAMP_UP=30 `
              DURATION=120 `
              LOOP_COUNT=-1 `
              AZURE_TENANT_ID=$tenantId `
              AZURE_CLIENT_ID=$clientId `
              AZURE_CLIENT_SECRET=$clientSecret

    Write-Step "Setup Complete"
    Write-Host "Load test '$TestId' is ready to run." -ForegroundColor Green
    Write-Host "Run with: .\setup-load-testing.ps1 -Action run -Profile standard" -ForegroundColor White
}

function Invoke-Run {
    Write-Step "Verifying Prerequisites"
    if (-not (Test-AzureCLI)) { return }

    $envFile = Join-Path (Split-Path $ScriptDir -Parent) ".env"
    $tenantId = ""; $clientId = ""; $clientSecret = ""
    if (Test-Path $envFile) {
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^AZURE_TENANT_ID="?([^"]+)"?') { $tenantId = $Matches[1] }
            if ($_ -match '^AZURE_CLIENT_ID="?([^"]+)"?') { $clientId = $Matches[1] }
            if ($_ -match '^AZURE_CLIENT_SECRET="?([^"]+)"?') { $clientSecret = $Matches[1] }
        }
    }

    $profile = $Profiles[$Profile]
    Write-Step "Running Load Test (Profile: $Profile)"
    Write-Host "  Virtual Users: $($profile.Threads)" -ForegroundColor White
    Write-Host "  Ramp Up:       $($profile.RampUp)s" -ForegroundColor White
    Write-Host "  Duration:      $($profile.Duration)s" -ForegroundColor White

    $runId = "run-$(Get-Date -Format 'yyyyMMdd-HHmmss')-$Profile"

    az load test-run create `
        --load-test-resource $LoadTestResource `
        --resource-group $ResourceGroup `
        --test-id $TestId `
        --test-run-id $runId `
        --display-name "Load Test - $Profile - $(Get-Date -Format 'yyyy-MM-dd HH:mm')" `
        --description "Profile: $Profile | Users: $($profile.Threads) | Duration: $($profile.Duration)s" `
        --env THREADS=$($profile.Threads) `
              RAMP_UP=$($profile.RampUp) `
              DURATION=$($profile.Duration) `
              LOOP_COUNT=-1 `
              AZURE_TENANT_ID=$tenantId `
              AZURE_CLIENT_ID=$clientId `
              AZURE_CLIENT_SECRET=$clientSecret

    Write-Step "Test Run Started"
    Write-Host "Run ID: $runId" -ForegroundColor Green
    Write-Host "Monitor in Azure Portal: https://portal.azure.com/#view/Microsoft_Azure_CloudNativeTesting/NewReport" -ForegroundColor White
}

function Invoke-Results {
    Write-Step "Fetching Recent Test Runs"
    if (-not (Test-AzureCLI)) { return }

    az load test-run list `
        --load-test-resource $LoadTestResource `
        --resource-group $ResourceGroup `
        --test-id $TestId `
        --query "[].{RunId:testRunId, Status:status, StartTime:startDateTime, Duration:duration, VUsers:virtualUsers}" `
        -o table
}

function Invoke-Cleanup {
    Write-Step "Cleaning Up Load Test"
    if (-not (Test-AzureCLI)) { return }

    $confirm = Read-Host "Delete load test '$TestId' and all test runs? (y/N)"
    if ($confirm -eq "y") {
        az load test delete `
            --load-test-resource $LoadTestResource `
            --resource-group $ResourceGroup `
            --test-id $TestId `
            --yes

        Write-Host "Load test deleted." -ForegroundColor Green
    } else {
        Write-Host "Cancelled." -ForegroundColor Yellow
    }
}

switch ($Action) {
    "setup"   { Invoke-Setup }
    "run"     { Invoke-Run }
    "results" { Invoke-Results }
    "cleanup" { Invoke-Cleanup }
}
