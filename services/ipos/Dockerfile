# Use official Python image as base
# Python 3.12+ is required for this application
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY services/ipos/requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy shared directory
COPY shared /app/shared

# Copy application code
COPY services/ipos /app

# Set environment variables for Azure Container Apps
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PORT=8006

# Expose port
EXPOSE 8006

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8006/api/health || exit 1

# Run FastAPI app with proper host binding for Azure
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8006} --workers 1"]

