# Setting Up Azure Container App Environment with System Managed Identity

This guide walks you through provisioning a system-assigned managed identity for your Container App Environment and configuring it to pull images from Azure Container Registry (ACR).

## Prerequisites

- Azure CLI installed and configured
- Access to Azure subscription
- Resource groups created:
  - `lexie-rg-uat` (for UAT environment)
  - `lexie-rg` (for production environment)
- Azure Container Registry: `analystregistry1`

## Step-by-Step Setup

### Step 1: Create Container App Environment (if not exists)

#### For UAT Environment:
```bash
az containerapp env create \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --location eastus
```

#### For Production Environment:
```bash
az containerapp env create \
  --name lexie-production-env \
  --resource-group lexie-rg \
  --location eastus
```

### Step 2: Enable System-Assigned Managed Identity

#### For UAT Environment:
```bash
az containerapp env identity assign \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --system-assigned
```

#### For Production Environment:
```bash
az containerapp env identity assign \
  --name lexie-production-env \
  --resource-group lexie-rg \
  --system-assigned
```

**Note:** If the environment already has a system-assigned identity, this command will show it. You can verify with:
```bash
az containerapp env show \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --query identity
```

### Step 3: Get the Managed Identity Principal ID

#### For UAT Environment:
```bash
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --query identity.principalId -o tsv)

echo "UAT Environment Principal ID: $ENV_PRINCIPAL_ID"
```

#### For Production Environment:
```bash
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name lexie-production-env \
  --resource-group lexie-rg \
  --query identity.principalId -o tsv)

echo "Production Environment Principal ID: $ENV_PRINCIPAL_ID"
```

### Step 4: Grant AcrPull Permission to Managed Identity

Replace `<subscription-id>` and `<acr-resource-group>` with your actual values.

#### For UAT Environment:
```bash
# Get the principal ID
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --query identity.principalId -o tsv)

# Grant AcrPull permission
az role assignment create \
  --assignee $ENV_PRINCIPAL_ID \
  --role "AcrPull" \
  --scope /subscriptions/<subscription-id>/resourceGroups/<acr-resource-group>/providers/Microsoft.ContainerRegistry/registries/analystregistry1
```

#### For Production Environment:
```bash
# Get the principal ID
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name lexie-production-env \
  --resource-group lexie-rg \
  --query identity.principalId -o tsv)

# Grant AcrPull permission
az role assignment create \
  --assignee $ENV_PRINCIPAL_ID \
  --role "AcrPull" \
  --scope /subscriptions/<subscription-id>/resourceGroups/<acr-resource-group>/providers/Microsoft.ContainerRegistry/registries/analystregistry1
```

### Step 5: Link ACR to Container App Environment

This step links the ACR to the environment so all Container Apps in that environment can pull images.

#### For UAT Environment:
```bash
az containerapp env registry add \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --server analystregistry1.azurecr.io \
  --registry-identity system
```

#### For Production Environment:
```bash
az containerapp env registry add \
  --name lexie-production-env \
  --resource-group lexie-rg \
  --server analystregistry1.azurecr.io \
  --registry-identity system
```

### Step 6: Verify Configuration

#### Check Environment Identity:
```bash
az containerapp env show \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --query identity
```

#### Check Registry Linkage:
```bash
az containerapp env registry list \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat
```

#### Check Role Assignments:
```bash
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name lexie-uat-env \
  --resource-group lexie-rg-uat \
  --query identity.principalId -o tsv)

az role assignment list \
  --assignee $ENV_PRINCIPAL_ID \
  --scope /subscriptions/<subscription-id>/resourceGroups/<acr-resource-group>/providers/Microsoft.ContainerRegistry/registries/analystregistry1
```

## Complete Setup Script

Here's a complete script for UAT environment setup:

```bash
#!/bin/bash

# Configuration
ENV_NAME="lexie-uat-env"
RESOURCE_GROUP="lexie-rg-uat"
ACR_NAME="analystregistry1"
SUBSCRIPTION_ID="<your-subscription-id>"
ACR_RG="<acr-resource-group>"  # Resource group where ACR is located
LOCATION="eastus"

echo "=== Step 1: Creating Container App Environment ==="
az containerapp env create \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --location $LOCATION \
  --output none && echo "✓ Environment created" || echo "⚠ Environment may already exist"

echo -e "\n=== Step 2: Enabling System-Assigned Managed Identity ==="
az containerapp env identity assign \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --system-assigned \
  --output none && echo "✓ Managed identity enabled"

echo -e "\n=== Step 3: Getting Managed Identity Principal ID ==="
ENV_PRINCIPAL_ID=$(az containerapp env show \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --query identity.principalId -o tsv)
echo "Principal ID: $ENV_PRINCIPAL_ID"

echo -e "\n=== Step 4: Granting AcrPull Permission ==="
az role assignment create \
  --assignee $ENV_PRINCIPAL_ID \
  --role "AcrPull" \
  --scope /subscriptions/$SUBSCRIPTION_ID/resourceGroups/$ACR_RG/providers/Microsoft.ContainerRegistry/registries/$ACR_NAME \
  --output none && echo "✓ AcrPull permission granted"

echo -e "\n=== Step 5: Linking ACR to Environment ==="
az containerapp env registry add \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --server $ACR_NAME.azurecr.io \
  --registry-identity system \
  --output none && echo "✓ ACR linked to environment"

echo -e "\n=== Step 6: Verification ==="
echo "Environment Identity:"
az containerapp env show \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP \
  --query identity

echo -e "\nLinked Registries:"
az containerapp env registry list \
  --name $ENV_NAME \
  --resource-group $RESOURCE_GROUP

echo -e "\n✓ Setup Complete!"
```

## Service Principal Setup (for GitHub Actions)

Your GitHub Actions workflow uses a service principal (`github-actions-services-deploy`). Ensure it has the following permissions:

### Required Permissions:

1. **AcrPush** - For pushing images to ACR during build step
2. **AcrPull** - For configuring Container App registry access during deploy step
3. **Contributor** - For deploying Container Apps

### Grant Permissions:

```bash
SP_NAME="github-actions-services-deploy"
SP_OBJECT_ID=$(az ad sp list --display-name $SP_NAME --query '[0].id' -o tsv)

# Grant AcrPush
az role assignment create \
  --assignee $SP_OBJECT_ID \
  --role "AcrPush" \
  --scope /subscriptions/<subscription-id>/resourceGroups/<acr-rg>/providers/Microsoft.ContainerRegistry/registries/analystregistry1

# Grant AcrPull
az role assignment create \
  --assignee $SP_OBJECT_ID \
  --role "AcrPull" \
  --scope /subscriptions/<subscription-id>/resourceGroups/<acr-rg>/providers/Microsoft.ContainerRegistry/registries/analystregistry1

# Grant Contributor on resource groups
az role assignment create \
  --assignee $SP_OBJECT_ID \
  --role "Contributor" \
  --scope /subscriptions/<subscription-id>/resourceGroups/lexie-rg-uat

az role assignment create \
  --assignee $SP_OBJECT_ID \
  --role "Contributor" \
  --scope /subscriptions/<subscription-id>/resourceGroups/lexie-rg
```

## GitHub Secrets Required

Make sure these secrets are configured in your GitHub repository:

- `AZURE_CREDENTIALS` - Service principal credentials (JSON format)
- `AZURE_CLIENT_ID` - Service principal App ID (for ACR login)
- `AZURE_CLIENT_SECRET` - Service principal secret (for ACR login)

## Troubleshooting

### Error: "Managed identity not found"
- Ensure Step 2 completed successfully
- Verify with: `az containerapp env show --name <env-name> --resource-group <rg> --query identity`

### Error: "UNAUTHORIZED: authentication required"
- Verify AcrPull is granted to the environment's managed identity
- Check registry linkage: `az containerapp env registry list --name <env-name> --resource-group <rg>`

### Error: "Failed to provision revision"
- Ensure ACR is linked to the environment
- Verify the image exists in ACR
- Check Container App logs for more details

## Summary

After completing these steps:
1. ✅ Container App Environment has system-assigned managed identity
2. ✅ Managed identity has AcrPull permission on ACR
3. ✅ ACR is linked to the environment
4. ✅ Service principal has necessary permissions for CI/CD
5. ✅ GitHub Actions workflow uses service principal for ACR login

Your Container Apps will now be able to pull images from ACR using the environment's managed identity!




