import os
import logging
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import google.generativeai as genai
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response


logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Gemini API Server",
    description="API server for Google's Gemini models",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is required")

genai.configure(api_key=GEMINI_API_KEY)

REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'HTTP request latency', ['endpoint'])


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
            
            formatted_messages = []
            for msg in request.messages:
                formatted_messages.append({"role": msg.role, "parts": [msg.content]})
            
            
            model = genai.GenerativeModel(
                model_name=request.model,
                generation_config={
                    "temperature": request.temperature,
                    "max_output_tokens": request.max_tokens,
                }
            )
                        
            response = model.generate_content(formatted_messages)
                        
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