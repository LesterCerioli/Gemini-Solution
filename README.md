# Gemini Docker Deployment

A complete Docker setup for Google's Gemini API with web interface, database, and monitoring.

## Quick Start

1. **Clone and setup:**
```bash
git clone <repository>
cd gemini-docker
cp .env.example .env


Here's a custom Dockerfile and docker-compose.yml configuration for running Google's Gemini API. This setup includes both the API server and a web-based chat interface.

## Dockerfile

```dockerfile
# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create a non-root user
RUN useradd -m -u 1000 gemini-user && chown -R gemini-user:gemini-user /app
USER gemini-user

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python", "app.py"]
```

## docker-compose.yml

```yaml
version: '3.8'

services:
  # Gemini API Server
  gemini-api:
    build: .
    image: gemini-api:latest
    container_name: gemini-api
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY:-your-api-key-here}
      - PORT=8000
      - LOG_LEVEL=INFO
      - MAX_TOKENS=8192
      - TEMPERATURE=0.7
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
    networks:
      - gemini-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 5s

  # Web Interface for Gemini
  gemini-web:
    image: nginx:alpine
    container_name: gemini-web
    restart: unless-stopped
    ports:
      - "8080:80"
    volumes:
      - ./web:/usr/share/nginx/html
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - gemini-api
    networks:
      - gemini-network

  # Redis for caching (optional)
  redis:
    image: redis:7-alpine
    container_name: gemini-redis
    restart: unless-stopped
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    command: redis-server --appendonly yes
    networks:
      - gemini-network

  # PostgreSQL for storing conversations (optional)
  postgres:
    image: postgres:15-alpine
    container_name: gemini-postgres
    restart: unless-stopped
    environment:
      - POSTGRES_DB=gemini_db
      - POSTGRES_USER=gemini_user
      - POSTGRES_PASSWORD=${DB_PASSWORD:-changeme123}
    ports:
      - "5432:5432"
    volumes:
      - postgres-data:/var/lib/postgresql/data
      - ./init.sql:/docker-entrypoint-initdb.d/init.sql
    networks:
      - gemini-network

  # pgAdmin for database management (optional)
  pgadmin:
    image: dpage/pgadmin4:latest
    container_name: gemini-pgadmin
    restart: unless-stopped
    environment:
      - PGADMIN_DEFAULT_EMAIL=admin@example.com
      - PGADMIN_DEFAULT_PASSWORD=admin123
    ports:
      - "5050:80"
    depends_on:
      - postgres
    networks:
      - gemini-network

  # Monitoring with Prometheus and Grafana (optional)
  prometheus:
    image: prom/prometheus:latest
    container_name: gemini-prometheus
    restart: unless-stopped
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.console.libraries=/etc/prometheus/console_libraries'
      - '--web.console.templates=/etc/prometheus/consoles'
      - '--storage.tsdb.retention.time=200h'
      - '--web.enable-lifecycle'
    networks:
      - gemini-network

  grafana:
    image: grafana/grafana:latest
    container_name: gemini-grafana
    restart: unless-stopped
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin123
    volumes:
      - grafana-data:/var/lib/grafana
      - ./grafana/provisioning:/etc/grafana/provisioning
    depends_on:
      - prometheus
    networks:
      - gemini-network

networks:
  gemini-network:
    driver: bridge
    name: gemini-network

volumes:
  redis-data:
    driver: local
  postgres-data:
    driver: local
  prometheus-data:
    driver: local
  grafana-data:
    driver: local
```

## Supporting Files

### 1. requirements.txt
```
google-generativeai==0.3.0
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0
python-multipart==0.0.6
redis==5.0.1
psycopg2-binary==2.9.9
sqlalchemy==2.0.23
python-jose[cryptography]==3.3.0
passlib[bcrypt]==1.7.4
python-dotenv==1.0.0
requests==2.31.0
prometheus-client==0.19.0
aiohttp==3.9.1
```

### 2. app.py (Main Application)
```python
import os
import logging
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import google.generativeai as genai
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# Configure logging
logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Gemini API Server",
    description="API server for Google's Gemini models",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is required")

genai.configure(api_key=GEMINI_API_KEY)

# Prometheus metrics
REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'HTTP request latency', ['endpoint'])

# Pydantic models
class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender (user/assistant)")
    content: str = Field(..., description="Content of the message")

class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="List of messages in the conversation")
    model: str = Field(default="gemini-pro", description="Model to use")
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1, le=8192)
    stream: Optional[bool] = Field(default=False)

class ChatResponse(BaseModel):
    message: Message
    usage: dict
    model: str

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "gemini-api"}

@app.get("/models")
async def list_models():
    """List available Gemini models"""
    try:
        models = genai.list_models()
        return {
            "models": [model.name for model in models],
            "total": len(models)
        }
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/completions")
async def chat_completion(request: ChatRequest):
    """Generate chat completion using Gemini"""
    with REQUEST_LATENCY.labels(endpoint='/chat/completions').time():
        try:
            # Prepare messages for Gemini
            formatted_messages = []
            for msg in request.messages:
                formatted_messages.append({"role": msg.role, "parts": [msg.content]})
            
            # Initialize model
            model = genai.GenerativeModel(
                model_name=request.model,
                generation_config={
                    "temperature": request.temperature,
                    "max_output_tokens": request.max_tokens,
                }
            )
            
            # Generate response
            response = model.generate_content(formatted_messages)
            
            # Prepare response
            result = ChatResponse(
                message=Message(
                    role="assistant",
                    content=response.text
                ),
                usage={
                    "prompt_tokens": len(str(formatted_messages)),
                    "completion_tokens": len(response.text),
                    "total_tokens": len(str(formatted_messages)) + len(response.text)
                },
                model=request.model
            )
            
            REQUEST_COUNT.labels(
                method='POST',
                endpoint='/chat/completions',
                status='200'
            ).inc()
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating completion: {e}")
            REQUEST_COUNT.labels(
                method='POST',
                endpoint='/chat/completions',
                status='500'
            ).inc()
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Gemini API Server",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
```

### 3. .env.example
```env
# Gemini API Configuration
GEMINI_API_KEY=your_gemini_api_key_here

# Server Configuration
PORT=8000
LOG_LEVEL=INFO
MAX_TOKENS=8192
TEMPERATURE=0.7

# Database Configuration (Optional)
DB_HOST=postgres
DB_PORT=5432
DB_NAME=gemini_db
DB_USER=gemini_user
DB_PASSWORD=changeme123

# Redis Configuration (Optional)
REDIS_HOST=redis
REDIS_PORT=6379
REDIS_DB=0
```

### 4. docker-compose.dev.yml (Development override)
```yaml
version: '3.8'

services:
  gemini-api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
      - "5678:5678"  # For debugpy
    environment:
      - PYTHONUNBUFFERED=1
      - PYTHONDONTWRITEBYTECODE=1
    volumes:
      - .:/app
      - ./logs:/app/logs
    command: python -m debugpy --listen 0.0.0.0:5678 --wait-for-client app.py
    develop:
      watch:
        - action: sync
          path: .
          target: /app
        - action: rebuild
          path: requirements.txt
```

### 5. README.md
```markdown
# Gemini Docker Deployment

A complete Docker setup for Google's Gemini API with web interface, database, and monitoring.

## Quick Start

1. **Clone and setup:**
```bash
git clone <repository>
cd gemini-docker
cp .env.example .env
```

2. **Edit .env file with your Gemini API key:**
```env
GEMINI_API_KEY=your_actual_api_key_here
```

3. **Start all services:**
```bash
docker-compose up -d
```

4. **Start only essential services:**
```bash
docker-compose up -d gemini-api gemini-web
```

## Services

- **gemini-api**: FastAPI server on port 8000
- **gemini-web**: Nginx web interface on port 8080
- **redis**: Cache server on port 6379
- **postgres**: Database on port 5432
- **pgadmin**: Database admin on port 5050
- **prometheus**: Metrics on port 9090
- **grafana**: Dashboards on port 3000

## API Endpoints

- `GET /` - Server info
- `GET /health` - Health check
- `GET /models` - List available models
- `POST /chat/completions` - Chat completion
- `GET /metrics` - Prometheus metrics

## Development

For development with hot reload:
```bash
docker-compose -f docker-compose.yml -f docker-compose.dev.yml up
```

## Environment Variables

See `.env.example` for all available options.

## Monitoring

Access Grafana at http://localhost:3000 (admin/admin123)

## Notes

- Replace API keys in .env file
- Adjust resource limits based on your hardware
- Use HTTPS in production
- Implement authentication for production use
```

## Usage Instructions

1. **Get a Gemini API key** from [Google AI Studio](https://makersuite.google.com/app/apikey)

2. **Clone and setup:**
```bash
mkdir gemini-docker && cd gemini-docker
# Copy all the files above into this directory
cp .env.example .env
# Edit .env with your API key
```

3. **Build and run:**
```bash
# For production (all services)
docker-compose up -d --build

# For development with hot reload
docker-compose -f docker-compose.yml -f docker-compose.dev.yml up

# Minimal setup (just API)
docker-compose up -d gemini-api
```

4. **Access services:**
   - API: http://localhost:8000
   - Web UI: http://localhost:8080
   - API Docs: http://localhost:8000/docs
   - Metrics: http://localhost:8000/metrics

