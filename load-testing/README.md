# Azure Load Testing - Lexie Backend

Load testing configuration for the Lexie Word Add-in Backend using Azure Load Testing (managed JMeter).

## Quick Start

### 1. Prerequisites

```powershell
# Ensure Azure CLI is installed and in PATH
$env:PATH = "C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin;" + $env:PATH

# Login to Azure
az login --tenant b25ccd44-0c4d-413d-ab59-1f5879a7d581

# Install the load testing extension (one-time)
az extension add --name load
```

### 2. Run a Smoke Test (Quick Validation)

```powershell
cd "Lexie Add-in\Backend\load-testing"
.\setup-load-testing.ps1 -Action run -Profile smoke
```

### 3. Run a Standard Load Test

```powershell
.\setup-load-testing.ps1 -Action run -Profile standard
```

### 4. View Results

```powershell
.\setup-load-testing.ps1 -Action results
```

Or view in the [Azure Portal](https://portal.azure.com/#view/Microsoft_Azure_CloudNativeTesting/NewReport).

## Load Test Profiles

| Profile    | Virtual Users | Ramp Up | Duration | Use Case                          |
|------------|:------------:|:-------:|:--------:|-----------------------------------|
| smoke      | 2            | 5s      | 30s      | Quick validation after deployment |
| standard   | 10           | 30s     | 2 min    | Normal load baseline              |
| stress     | 50           | 60s     | 5 min    | Find breaking points              |
| spike      | 100          | 10s     | 3 min    | Sudden traffic burst              |
| endurance  | 20           | 60s     | 30 min   | Memory leaks, stability           |

## Endpoints Under Test

| Endpoint             | Method | Service              | Thread Group          |
|----------------------|--------|----------------------|-----------------------|
| `/api/health`        | GET    | All services         | Health Check          |
| `/chat-lexie`        | POST   | Chat Service         | Chat Lexie            |
| `/edit-lexie`        | POST   | Edit Service         | Edit Lexie            |
| `/process-markdown`  | POST   | Edit Service         | Document Processing   |
| `/api/specs-extraction` | POST | IPOS Service      | IPOS (disabled by default) |

## Files

| File                       | Purpose                                          |
|----------------------------|--------------------------------------------------|
| `lexie-load-test.jmx`     | JMeter test plan with all endpoint definitions   |
| `load-test-config.yaml`   | Azure Load Testing configuration                 |
| `.env.loadtest`            | Environment variables template                   |
| `setup-load-testing.ps1`  | PowerShell script for setup/run/results/cleanup  |

## Azure Resources

| Resource              | Value                                              |
|-----------------------|----------------------------------------------------|
| Load Test Resource    | `lexie-load-testing`                               |
| Resource Group        | `lexie-rg-uat`                                     |
| Region                | Southeast Asia                                     |
| Subscription          | Azure subscription 1                               |

## Environment Variables

These variables control the load test behavior and can be overridden per run:

| Variable       | Default | Description                          |
|----------------|---------|--------------------------------------|
| `TARGET_HOST`  | UAT URL | Target backend hostname              |
| `TARGET_PORT`  | 443     | Target port                          |
| `PROTOCOL`     | https   | HTTP or HTTPS                        |
| `THREADS`      | 10      | Number of concurrent virtual users   |
| `RAMP_UP`      | 30      | Seconds to reach full load           |
| `DURATION`     | 120     | Total test duration in seconds       |
| `LOOP_COUNT`   | -1      | Iterations per thread (-1=infinite)  |
<!-- | `IPOS_HOST`    | UAT URL | IPOS Container App hostname          | -->

## CI/CD Integration

A GitHub Actions workflow is available at `.github/workflows/load-testing.yml`. It can be triggered manually from the Actions tab with profile and target environment selection.

## Failure Criteria

The test automatically fails if:
- Average response time for health check exceeds 2 seconds
- Overall error rate exceeds 10%
- 90th percentile response time exceeds 30 seconds
- Error rate exceeds 80% within a 60-second window (auto-stop)

## Customizing the Test Plan

To modify endpoints or add new ones:

1. Install [Apache JMeter](https://jmeter.apache.org/download_jmeter.cgi) locally
2. Open `lexie-load-test.jmx` in JMeter GUI
3. Add/modify Thread Groups and HTTP Samplers
4. Save and update `load-test-config.yaml` if needed
5. Re-upload: `.\setup-load-testing.ps1 -Action setup`
