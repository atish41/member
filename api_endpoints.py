
# API Endpoints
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
from main import create_index, load_index, load_documents_from_directory, get_file_metadata, create_chat_engine, save_chat_history, get_combined_system_prompt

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

# Global variables
current_chat_engines = {}
system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
Be concise, accurate, and helpful in your responses."""

additional_prompt=""

# Pydantic Models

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


@app.get("/")
async def root():
    return {"message": "RAG Chatbot Admin API", "status": "running"}

# Collection Management Endpoints
@app.get("/collections", response_model=List[CollectionResponse])
async def list_collections():
    """Get all available collections"""
    try:
        collections = qdrant_client_instance.get_collections().collections
        result = []
        for collection in collections:
            collection_info = qdrant_client_instance.get_collection(collection.name)
            result.append(CollectionResponse(
                name=collection.name,
                vectors_count=collection_info.vectors_count or 0,
                points_count=collection_info.points_count or 0
            ))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching collections: {str(e)}")

# @app.post("/collections/{collection_name}")
# async def create_collection(collection_name: str):
#     """Create a new empty collection"""
#     try:
#         # Create empty vector store to initialize collection
#         vector_store = QdrantVectorStore(client=qdrant_client_instance, collection_name=collection_name)
#         # Initialize with a dummy document to create the collection structure
#         temp_doc = SimpleDirectoryReader(input_files=[]).load_data()
#         if not temp_doc:
#             # Create minimal collection structure
#             from qdrant_client.models import Distance, VectorParams
#             qdrant_client_instance.create_collection(
#                 collection_name=collection_name,
#                 vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
#             )
        
#         return {"message": f"Collection '{collection_name}' created successfully"}
@app.post("/collections/{collection_name}")
async def create_collection(collection_name: str):
    """Create a new empty collection"""
    try:
        # Create minimal collection structure directly with Qdrant
        from qdrant_client.models import Distance, VectorParams
        qdrant_client_instance.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
        )
        return {"message": f"Collection '{collection_name}' created successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating collection: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating collection: {str(e)}")

@app.delete("/collections/{collection_name}")
async def delete_collection(collection_name: str):
    """Delete a collection"""
    try:
        qdrant_client_instance.delete_collection(collection_name)
        # Remove from cache if exists
        if collection_name in current_chat_engines:
            del current_chat_engines[collection_name]
        return {"message": f"Collection '{collection_name}' deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting collection: {str(e)}")

@app.get("/collections/{collection_name}/info")
async def get_collection_info(collection_name: str):
    """Get detailed information about a collection"""
    try:
        collection_info = qdrant_client_instance.get_collection(collection_name)
        return {
            "name": collection_name,
            "vectors_count": collection_info.vectors_count,
            "points_count": collection_info.points_count,
            "status": collection_info.status,
            "config": collection_info.config.dict() if hasattr(collection_info, 'config') else {}
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {str(e)}")

# File Upload Endpoints
@app.post("/collections/{collection_name}/upload", response_model=FileUploadResponse)
async def upload_files(
    collection_name: str,
    files: List[UploadFile] = File(...)
):
    """Upload files to a specific collection"""
    try:
        # Check if collection exists
        collections = qdrant_client_instance.get_collections().collections
        collection_names = [c.name for c in collections]
        
        # Create temp directory for uploaded files
        temp_dir = tempfile.mkdtemp()
        processed_files = []
        
        try:
            # Save uploaded files to temp directory
            for file in files:
                file_path = os.path.join(temp_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    content = await file.read()
                    buffer.write(content)
                processed_files.append(file.filename)
            
            # Load documents from temp directory
            documents = load_documents_from_directory(temp_dir)
            
            if not documents:
                raise HTTPException(status_code=400, detail="No valid documents found in uploaded files")
            
            # Create or update index
            if collection_name in collection_names:
                # Load existing index and add new documents
                index = load_index(collection_name)
                # Add new documents to existing index
                for doc in documents:
                    index.insert(doc)
            else:
                # Create new index with documents
                index = create_index(documents, collection_name)
            
            # Update chat engine cache
            current_chat_engines[collection_name] = create_chat_engine(index)
            
            return FileUploadResponse(
                message=f"Successfully processed {len(processed_files)} files",
                files_processed=processed_files,
                collection_name=collection_name
            )
            
        finally:
            # Clean up temp directory
            shutil.rmtree(temp_dir, ignore_errors=True)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading files: {str(e)}")

# User Management Endpoints
# @app.post("/users")
# async def create_user(user_data: UserCreate):
#     """Create a new user and return UUID"""
#     try:
#         user_id = str(uuid.uuid4())
#         user_info = {
#             'user_id': user_id,
#             'created_at': datetime.utcnow().isoformat(),
#             'name': user_data.name,
#             'email': user_data.email
#         }
        
#         if dynamodb:
#             users_table.put_item(Item=user_info)
        
#         return {
#             "user_id": user_id,
#             "message": "User created successfully",
#             "user_info": user_info
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error creating user: {str(e)}")

@app.get("/system_prompt",response_model=SystemPromptResponse)
async def get_system_prompt():
    """Get current system prompt configuraiton"""
    combined_prompt=get_combined_system_prompt()
    return SystemPromptResponse(
        system_prompt=system_prompt,
        additional_prompt=additional_prompt,
        combined_prompt=combined_prompt
    )


@app.post("/system-prompt/additional")
async def update_additional_prompt(prompt_data: SystemPromptUpdate):
    """Add or update additional prompt instructions"""
    global additional_prompt
    additional_prompt = prompt_data.additional_prompt
    
    # Clear existing chat engines to force recreation with new prompt
    global current_chat_engines
    current_chat_engines.clear()
    
    return {
        "message": "Additional prompt updated successfully",
        "additional_prompt": additional_prompt,
        "combined_prompt": get_combined_system_prompt()
    }



@app.delete("/system-prompt/additional")
async def clear_additional_prompt():
    """Clear additional prompt instructions"""
    global additional_prompt
    additional_prompt = ""
    
    # Clear existing chat engines to force recreation with base prompt
    global current_chat_engines
    current_chat_engines.clear()
    
    return {
        "message": "Additional prompt cleared successfully",
        "system_prompt": system_prompt
    }

@app.put("/system-prompt/base")
async def update_base_system_prompt(prompt_data: SystemPromptUpdate):
    """Update the base system prompt (use carefully)"""
    global system_prompt
    system_prompt = prompt_data.additional_prompt  # Reusing the model
    
    # Clear existing chat engines to force recreation with new base prompt
    global current_chat_engines
    current_chat_engines.clear()
    
    return {
        "message": "Base system prompt updated successfully",
        "system_prompt": system_prompt,
        "combined_prompt": get_combined_system_prompt()
    }



@app.post("/users")
async def create_user(user_data: UserCreate):
    """Create a new user or return existing user_id"""
    try:
        # Check if user exists by email
        if dynamodb and user_data.email:
            response = users_table.scan(
                FilterExpression='email = :email',
                ExpressionAttributeValues={':email': user_data.email}
            )
            items = response.get('Items', [])
            if items:
                user_info = items[0]
                return {
                    "user_id": user_info['user_id'],
                    "message": "User already exists",
                    "user_info": user_info
                }
        # Otherwise, create new user
        user_id = str(uuid.uuid4())
        user_info = {
            'user_id': user_id,
            'created_at': datetime.utcnow().isoformat(),
            'name': user_data.name,
            'email': user_data.email
        }
        if dynamodb:
            users_table.put_item(Item=user_info)
        return {
            "user_id": user_id,
            "message": "User created successfully",
            "user_info": user_info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating user: {str(e)}")

@app.get("/users/{user_id}")
async def get_user(user_id: str):
    """Get user information"""
    if not dynamodb:
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        response = users_table.get_item(Key={'user_id': user_id})
        if 'Item' not in response:
            raise HTTPException(status_code=404, detail="User not found")
        return response['Item']
    except ClientError as e:
        raise HTTPException(status_code=500, detail=f"Error fetching user: {str(e)}")

@app.get("/users/{user_id}/chat-history")
async def get_user_chat_history(user_id: str, collection_name: Optional[str] = None):
    """Get chat history for a user"""
    if not dynamodb:
        raise HTTPException(status_code=503, detail="Database not available")
    
    try:
        # Query chat history
        if collection_name:
            # Filter by collection as well
            response = chat_history_table.scan(
                FilterExpression='user_id = :uid AND collection_name = :cname',
                ExpressionAttributeValues={
                    ':uid': user_id,
                    ':cname': collection_name
                }
            )
        else:
            response = chat_history_table.scan(
                FilterExpression='user_id = :uid',
                ExpressionAttributeValues={':uid': user_id}
            )
        
        # Sort by timestamp
        items = sorted(response.get('Items', []), key=lambda x: x.get('timestamp', ''))
        return {"chat_history": items, "count": len(items)}
    except ClientError as e:
        raise HTTPException(status_code=500, detail=f"Error fetching chat history: {str(e)}")


# Add this helper function to get recent chat history
async def get_recent_chat_history(user_id: str, collection_name: str, limit: int = 4):
    """Get recent chat history for context (last 4-5 conversations)"""
    if not dynamodb:
        return []
    
    try:
        response = chat_history_table.scan(
            FilterExpression='user_id = :uid AND collection_name = :cname',
            ExpressionAttributeValues={
                ':uid': user_id,
                ':cname': collection_name
            }
        )
        
        # Sort by timestamp in descending order and get recent conversations
        items = sorted(response.get('Items', []), key=lambda x: x.get('timestamp', ''), reverse=True)
        recent_items = items[:limit]
        
        # Return in chronological order (oldest first for context)
        return list(reversed(recent_items))
    except Exception as e:
        print(f"Error fetching chat history: {e}")
        return []

# Chat Endpoints
# @app.post("/chat", response_model=ChatResponse)
# async def chat(message: ChatMessage):
#     """Chat with the RAG system"""
#     try:
#         # Get or create chat engine for collection
#         if message.collection_name not in current_chat_engines:
#             try:
#                 index = load_index(message.collection_name)
#                 current_chat_engines[message.collection_name] = create_chat_engine(index)
#             except Exception as e:
#                 raise HTTPException(status_code=404, detail=f"Collection '{message.collection_name}' not found or empty")
        
#         chat_engine = current_chat_engines[message.collection_name]
        
#         # Get response from chat engine
#         response = chat_engine.chat(message.message)
#         bot_response = str(response)
        
#         # Save to chat history
#         await save_chat_history(
#             message.user_id,
#             message.collection_name,
#             message.message,
#             bot_response
#         )
        
#         return ChatResponse(
#             response=bot_response,
#             user_id=message.user_id,
#             timestamp=datetime.utcnow().isoformat()
#         )
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")


# # Updated chat endpoint
# @app.post("/chat", response_model=ChatResponse)
# async def chat(message: ChatMessage):
#     """Chat with the RAG system with conversation history context"""
#     try:
#         # Get or create chat engine for collection
#         if message.collection_name not in current_chat_engines:
#             try:
#                 index = load_index(message.collection_name)
#                 current_chat_engines[message.collection_name] = create_chat_engine(index)
#             except Exception as e:
#                 raise HTTPException(status_code=404, detail=f"Collection '{message.collection_name}' not found or empty")
        
#         chat_engine = current_chat_engines[message.collection_name]
        
#         # Get recent chat history for context
#         recent_history = await get_recent_chat_history(message.user_id, message.collection_name, limit=5)
        
#         # Build conversation context
#         conversation_context = ""
#         if recent_history:
#             conversation_context = "\n\nPrevious conversation context:\n"
#             for chat in recent_history:
#                 conversation_context += f"User: {chat.get('user_message', '')}\n"
#                 conversation_context += f"Assistant: {chat.get('bot_response', '')}\n\n"
        
#         # Combine current message with context
#         contextual_message = f"{message.message}{conversation_context}"
        
#         # Get response from chat engine
#         response = chat_engine.chat(contextual_message)
#         bot_response = str(response)
        
#         # Save to chat history
#         await save_chat_history(
#             message.user_id,
#             message.collection_name,
#             message.message,  # Save original message, not with context
#             bot_response
#         )
        
#         return ChatResponse(
#             response=bot_response,
#             user_id=message.user_id,
#             timestamp=datetime.utcnow().isoformat()
#         )
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

# # Updated streaming chat endpoint
# @app.post("/chat/stream")
# async def chat_stream(message: ChatMessage):
#     """Stream chat response with conversation history context"""
#     try:
#         # Get or create chat engine for collection
#         if message.collection_name not in current_chat_engines:
#             index = load_index(message.collection_name)
#             # Create streaming chat engine
#             chat_engine = index.as_chat_engine(
#                 system_prompt=system_prompt,
#                 similarity_top_k=3,
#                 chat_mode="context",
#                 verbose=False,
#                 streaming=True,
#                 llm=llm
#             )
#             current_chat_engines[message.collection_name] = chat_engine
        
#         chat_engine = current_chat_engines[message.collection_name]
        
#         # Get recent chat history for context
#         recent_history = await get_recent_chat_history(message.user_id, message.collection_name, limit=5)
        
#         # Build conversation context
#         conversation_context = ""
#         if recent_history:
#             conversation_context = "\n\nPrevious conversation context:\n"
#             for chat in recent_history:
#                 conversation_context += f"User: {chat.get('user_message', '')}\n"
#                 conversation_context += f"Assistant: {chat.get('bot_response', '')}\n\n"
        
#         # Combine current message with context
#         contextual_message = f"{message.message}{conversation_context}"
        
#         # Create streaming response
#         async def generate_response():
#             response = chat_engine.stream_chat(contextual_message)
#             full_response = ""
#             for token in response.response_gen:
#                 full_response += token
#                 yield f"data: {json.dumps({'token': token, 'user_id': message.user_id})}\n\n"
            
#             # Save complete response to chat history
#             await save_chat_history(
#                 message.user_id,
#                 message.collection_name,
#                 message.message,  # Save original message, not with context
#                 full_response
#             )
            
#             yield f"data: {json.dumps({'done': True, 'user_id': message.user_id})}\n\n"
        
#         return StreamingResponse(
#             generate_response(),
#             media_type="text/plain",
#             headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
#         )
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing streaming chat: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """Chat with the RAG system with conversation history context"""
    try:
        # Get or create chat engine for collection
        if message.collection_name not in current_chat_engines:
            try:
                index = load_index(message.collection_name)
                current_chat_engines[message.collection_name] = create_chat_engine(index)
            except Exception as e:
                raise HTTPException(status_code=404, detail=f"Collection '{message.collection_name}' not found or empty")
        
        chat_engine = current_chat_engines[message.collection_name]
        
        # Get recent chat history for context
        recent_history = await get_recent_chat_history(message.user_id, message.collection_name, limit=5)
        
        # Build conversation context
        conversation_context = ""
        if recent_history:
            conversation_context = "\n\nPrevious conversation context:\n"
            for chat in recent_history:
                conversation_context += f"User: {chat.get('user_message', '')}\n"
                conversation_context += f"Assistant: {chat.get('bot_response', '')}\n\n"
        
        # Combine current message with context
        contextual_message = f"{message.message}{conversation_context}"
        
        # Get response from chat engine
        response = chat_engine.chat(contextual_message)
        bot_response = str(response)
        
        # Save to chat history
        await save_chat_history(
            message.user_id,
            message.collection_name,
            message.message,
            bot_response
        )
        
        return ChatResponse(
            response=bot_response,
            user_id=message.user_id,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

# Updated streaming chat function (replace your existing one)
@app.post("/chat/stream")
async def chat_stream(message: ChatMessage):
    """Stream chat response with conversation history context"""
    try:
        # Get or create chat engine for collection
        if message.collection_name not in current_chat_engines:
            index = load_index(message.collection_name)
            # Create streaming chat engine with combined prompt
            combined_prompt = get_combined_system_prompt()
            chat_engine = index.as_chat_engine(
                system_prompt=combined_prompt,
                similarity_top_k=3,
                chat_mode="context",
                verbose=False,
                streaming=True,
                llm=llm
            )
            current_chat_engines[message.collection_name] = chat_engine
        
        chat_engine = current_chat_engines[message.collection_name]
        
        # Get recent chat history for context
        recent_history = await get_recent_chat_history(message.user_id, message.collection_name, limit=5)
        
        # Build conversation context
        conversation_context = ""
        if recent_history:
            conversation_context = "\n\nPrevious conversation context:\n"
            for chat in recent_history:
                conversation_context += f"User: {chat.get('user_message', '')}\n"
                conversation_context += f"Assistant: {chat.get('bot_response', '')}\n\n"
        
        # Combine current message with context
        contextual_message = f"{message.message}{conversation_context}"
        
        # Create streaming response
        async def generate_response():
            response = chat_engine.stream_chat(contextual_message)
            full_response = ""
            for token in response.response_gen:
                full_response += token
                yield f"data: {json.dumps({'token': token, 'user_id': message.user_id})}\n\n"
            
            # Save complete response to chat history
            await save_chat_history(
                message.user_id,
                message.collection_name,
                message.message,
                full_response
            )
            
            yield f"data: {json.dumps({'done': True, 'user_id': message.user_id})}\n\n"
        
        return StreamingResponse(
            generate_response(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing streaming chat: {str(e)}")

# @app.post("/chat/stream")
# async def chat_stream(message: ChatMessage):
#     """Stream chat response"""
#     try:
#         # Get or create chat engine for collection
#         if message.collection_name not in current_chat_engines:
#             index = load_index(message.collection_name)
#             # Create streaming chat engine
#             chat_engine = index.as_chat_engine(
#                 system_prompt=system_prompt,
#                 similarity_top_k=3,
#                 chat_mode="context",
#                 verbose=False,
#                 streaming=True,
#                 llm=llm
#             )
#             current_chat_engines[message.collection_name] = chat_engine
        
#         chat_engine = current_chat_engines[message.collection_name]
        
#         # Create streaming response
#         async def generate_response():
#             response = chat_engine.stream_chat(message.message)
#             full_response = ""
#             for token in response.response_gen:
#                 full_response += token
#                 yield f"data: {json.dumps({'token': token, 'user_id': message.user_id})}\n\n"
            
#             # Save complete response to chat history
#             await save_chat_history(
#                 message.user_id,
#                 message.collection_name,
#                 message.message,
#                 full_response
#             )
            
#             yield f"data: {json.dumps({'done': True, 'user_id': message.user_id})}\n\n"
        
#         return StreamingResponse(
#             generate_response(),
#             media_type="text/plain",
#             headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
#         )
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing streaming chat: {str(e)}")

# Health Check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Qdrant connection
        qdrant_status = "connected"
        try:
            qdrant_client_instance.get_collections()
        except:
            qdrant_status = "disconnected"
        
        # Check DynamoDB connection
        dynamodb_status = "connected" if dynamodb else "not_configured"
        
        return {
            "status": "healthy",
            "qdrant": qdrant_status,
            "dynamodb": dynamodb_status,
            "active_collections": len(current_chat_engines),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)