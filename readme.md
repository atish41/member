# RAG Chatbot Admin API

A FastAPI-based admin interface for managing RAG (Retrieval-Augmented Generation) chatbots with Qdrant vector database and DynamoDB for user management and chat history.

## Features

### 🔧 Admin Features
- **Collection Management**: Create, delete, and list vector collections
- **File Upload**: Upload PDF, TXT, DOCX, CSV, and MD files to collections
- **User Management**: Create users with unique UUIDs
- **Chat History**: Store and retrieve chat interactions
- **Health Monitoring**: API health checks and status monitoring

### 💬 Chat Features
- **Context-Aware Chat**: RAG-powered conversations using uploaded documents
- **Streaming Support**: Real-time streaming responses
- **Multi-Collection Support**: Switch between different knowledge bases
- **Chat History Tracking**: Persistent conversation storage

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │────│   FastAPI       │────│   Qdrant        │
│   (Admin UI)    │    │   Backend       │    │   Vector DB     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                              │
                       ┌─────────────────┐
                       │   DynamoDB      │
                       │   (Users &      │
                       │   Chat History) │
                       └─────────────────┘
```

## Setup Instructions

### 1. Environment Setup

```bash
# Clone the repository
git clone <your-repo>
cd rag-chatbot-admin

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:
- `API_KEY`: OpenAI API key
- `QDRANT_URL`: Qdrant database URL
- `QDRANT_API_KEY`: Qdrant API key
- `AWS_ACCESS_KEY_ID`: AWS access key
- `AWS_SECRET_ACCESS_KEY`: AWS secret key
- `AWS_REGION`: AWS region (default: us-east-1)

### 3. Database Setup

Create DynamoDB tables:

```bash
python dynamodb_setup.py create
```

### 4. Start the API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Documentation

### Interactive API Docs
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Core Endpoints

#### Collection Management
- `GET /collections` - List all collections
- `POST /collections/{collection_name}` - Create new collection
- `DELETE /collections/{collection_name}` - Delete collection
- `GET /collections/{collection_name}/info` - Get collection details
- `POST /collections/{collection_name}/upload` - Upload files to collection

#### User Management
- `POST /users` - Create new user
- `GET /users/{user_id}` - Get user info
- `GET /users/{user_id}/chat-history` - Get chat history

#### Chat
- `POST /chat` - Send chat message
- `POST /chat/stream` - Stream chat response

#### System
- `GET /health` - Health check
- `GET /` - API info

## Usage Examples

### 1. Create a User
```