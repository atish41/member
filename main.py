from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uuid
import os
import tempfile
import shutil
from datetime import datetime
import boto3
from botocore.exceptions import ClientError
import json
import asyncio
from pathlib import Path

# Import your existing RAG components
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage, settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="RAG Chatbot Admin API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure as needed for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
API_KEY = os.getenv('API_KEY')
BASE_URL = os.getenv('BASE_URL', 'https://litellm.kisrv.com')
QDRANT_URL = os.getenv('QDRANT_URL', "https://61a20047-e7a1-4622-af3f-483dc03d4610.us-west-1-0.aws.cloud.qdrant.io:6333")
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.LfL-hXKgRXDMym1T_-OYdmBqgED6LiuaCe9tgL-v2y8")
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')

# Initialize LLM and Embedding Model
llm = OpenAI(
    model="gpt-4o",
    api_key=API_KEY,
    api_base=BASE_URL,
    temperature=0.4
)

embed_model = OpenAIEmbedding(
    model_name="text-embedding-ada-002",
    api_key=API_KEY,
    api_base=BASE_URL
)

settings.llm = llm
settings.embed_model = embed_model

# Initialize Qdrant Client
qdrant_client_instance = qdrant_client.QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

# Initialize DynamoDB
try:
    dynamodb = boto3.resource('dynamodb', region_name=AWS_REGION)
    chat_history_table = dynamodb.Table('test_member_chat_history')
    users_table = dynamodb.Table('test_membar_ai_users')
except Exception as e:
    print(f"Warning: DynamoDB not configured: {e}")
    dynamodb = None

# additional_prompt=""
# Global variables
current_chat_engines = {}
system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
Be concise, accurate, and helpful in your responses."""

additional_prompt=""

# Pydantic Models
class SystemPromptUpdate(BaseModel):
    additional_prompt:str

class SystemPromptResponse(BaseModel):
    system_prompt:str
    additional_prompt:str
    combined_prompt:str

class CollectionResponse(BaseModel):
    name: str
    vectors_count: int
    points_count: int

class UserCreate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None

class ChatMessage(BaseModel):
    user_id: str
    collection_name: str
    message: str

class ChatResponse(BaseModel):
    response: str
    user_id: str
    timestamp: str

class FileUploadResponse(BaseModel):
    message: str
    files_processed: List[str]
    collection_name: str

# Utility Functions
def get_file_metadata(file_path: str) -> Dict[str, Any]:
    """Generate metadata for each file"""
    return {
        "file_path": file_path,
        "page_numbers": True,
        "file_name": os.path.basename(file_path)
    }

def load_documents_from_directory(directory_path: str):
    """Load documents from directory"""
    documents = SimpleDirectoryReader(
        input_dir=directory_path,
        filename_as_id=True,
        recursive=True,
        required_exts=[".pdf", ".txt", ".docx", ".csv", ".md"],
        file_metadata=get_file_metadata
    ).load_data()
    return documents

def create_index(documents, collection_name: str):
    """Create vector index with documents"""
    vector_store = QdrantVectorStore(client=qdrant_client_instance, collection_name=collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents=documents,
        storage_context=storage_context,
        show_progress=True,
        embed_model=embed_model
    )
    return index

def load_index(collection_name: str):
    """Load existing index from collection"""
    vector_store = QdrantVectorStore(client=qdrant_client_instance, collection_name=collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    return index

def get_combined_system_prompt()->str:
    """combine base system prompt with additional prompt"""
    if additional_prompt.strip():
        return f"{system_prompt}\n\nAdditional Instructions:\n{additional_prompt}"
    return system_prompt

def create_chat_engine(index):
    """Create chat engine from index"""
    combined_prompt=get_combined_system_prompt()
    chat_engine = index.as_chat_engine(
        system_prompt=combined_prompt,
        similarity_top_k=3,
        chat_mode="context",
        verbose=False,
        streaming=False,
        llm=llm
    )
    return chat_engine

async def save_chat_history(user_id: str, collection_name: str, user_message: str, bot_response: str):
    """Save chat interaction to DynamoDB"""
    if not dynamodb:
        return
    
    try:
        chat_history_table.put_item(
            Item={
                'user_id': user_id,
                'timestamp': datetime.utcnow().isoformat(),
                'collection_name': collection_name,
                'user_message': user_message,
                'bot_response': bot_response,
                'chat_id': str(uuid.uuid4())
            }
        )
    except Exception as e:
        print(f"Error saving chat history: {e}")
