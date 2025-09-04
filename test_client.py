"""
Test client for the RAG Chatbot Admin API
This script demonstrates how to interact with all the API endpoints
"""

import requests
import json
import os
from typing import List, Optional

class RAGChatbotClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')
    
    def health_check(self):
        """Check API health"""
        response = requests.get(f"{self.base_url}/health")
        return response.json()
    
    # Collection Management
    def list_collections(self):
        """List all collections"""
        response = requests.get(f"{self.base_url}/collections")
        return response.json()
    
    def create_collection(self, collection_name: str):
        """Create a new collection"""
        response = requests.post(f"{self.base_url}/collections/{collection_name}")
        return response.json()
    
    def delete_collection(self, collection_name: str):
        """Delete a collection"""
        response = requests.delete(f"{self.base_url}/collections/{collection_name}")
        return response.json()
    
    def get_collection_info(self, collection_name: str):
        """Get collection information"""
        response = requests.get(f"{self.base_url}/collections/{collection_name}/info")
        return response.json()
    
    def upload_files(self, collection_name: str, file_paths: List[str]):
        """Upload files to a collection"""
        files = []
        try:
            for file_path in file_paths:
                if os.path.exists(file_path):
                    files.append(('files', (os.path.basename(file_path), open(file_path, 'rb'))))
                else:
                    print(f"Warning: File {file_path} not found")
            
            if not files:
                return {"error": "No valid files to upload"}
            
            response = requests.post(
                f"{self.base_url}/collections/{collection_name}/upload",
                files=files
            )
            return response.json()
        finally:
            # Close file handles
            for _, (_, file_handle) in files:
                file_handle.close()
    
    # User Management
    def create_user(self, name: Optional[str] = None, email: Optional[str] = None):
        """Create a new user"""
        data = {}
        if name:
            data["name"] = name
        if email:
            data["email"] = email
        
        response = requests.post(
            f"{self.base_url}/users",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data)
        )
        return response.json()
    
    def get_user(self, user_id: str):
        """Get user information"""
        response = requests.get(f"{self.base_url}/users/{user_id}")
        return response.json()
    
    def get_user_chat_history(self, user_id: str, collection_name: Optional[str] = None):
        """Get user chat history"""
        url = f"{self.base_url}/users/{user_id}/chat-history"
        params = {}
        if collection_name:
            params["collection_name"] = collection_name
        
        response = requests.get(url, params=params)
        return response.json()
    
    # Chat
    def chat(self, user_id: str, collection_name: str, message: str):
        """Send a chat message"""
        data = {
            "user_id": user_id,
            "collection_name": collection_name,
            "message": message
        }
        
        response = requests.post(
            f"{self.base_url}/chat",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data)
        )
        return response.json()
    
    def stream_chat(self, user_id: str, collection_name: str, message: str):
        """Send a streaming chat message"""
        data = {
            "user_id": user_id,
            "collection_name": collection_name,
            "message": message
        }
        
        response = requests.post(
            f"{self.base_url}/chat/stream",
            headers={"Content-Type": "application/json"},
            data=json.dumps(data),
            stream=True
        )
        
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8')
                if decoded_line.startswith('data: '):
                    data = json.loads(decoded_line[6:])
                    yield data

def demo_workflow():
    """Demonstrate a complete workflow"""
    client = RAGChatbotClient()
    
    print("🚀 RAG Chatbot API Demo")
    print("=" * 50)
    
    # 1. Health check
    print("\n1. Health Check")
    try:
        health = client.health_check()
        print(f"✅ API Status: {health.get('status')}")
        print(f"   Qdrant: {health.get('qdrant')}")
        print(f"   DynamoDB: {health.get('dynamodb')}")
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return
    
    # 2. List existing collections
    print("\n2. List Collections")
    try:
        collections = client.list_collections()
        print(f"📚 Found {len(collections)} collections:")
        for col in collections:
            print(f"   - {col['name']} ({col['points_count']} points)")
    except Exception as e:
        print(f"❌ Failed to list collections: {e}")
    
    # 3. Create a user
    print("\n3. Create User")
    try:
        user = client.create_user(name="kiran kumar", email="kiran@gmail.com")
        user_id = user["user_id"]
        print(f"✅ Created user: {user_id}")
    except Exception as e:
        print(f"❌ Failed to create user: {e}")
        return
    
    # 4. Create a collection (optional)
    collection_name = "demo_collection"
    print(f"\n4. Create Collection: {collection_name}")
    try:
        result = client.create_collection(collection_name)
        print(f"✅ {result['message']}")
    except Exception as e:
        print(f"⚠️  Collection creation: {e}")
    
    # 5. Upload files (if available)
    print("\n5. Upload Files")
    # You can add test files here
    test_files = ["test_document.txt", "sample.pdf"]  # Add your test files
    existing_files = [f for f in test_files if os.path.exists(f)]
    
    if existing_files:
        try:
            result = client.upload_files(collection_name, existing_files)
            print(f"✅ Uploaded files: {result.get('files_processed', [])}")
        except Exception as e:
            print(f"❌ Upload failed: {e}")
    else:
        print("⚠️  No test files found. Skipping upload.")
    
    # 6. Chat with the system
    print("\n6. Chat Test")
    try:
        response = client.chat(
            user_id=user_id,
            collection_name=collection_name,
            message="Hello! What can you tell me about the uploaded documents?"
        )
        print(f"🤖 Bot: {response.get('response', 'No response')}")
    except Exception as e:
        print(f"❌ Chat failed: {e}")
    
    # 7. Get chat history
    print("\n7. Chat History")
    try:
        history = client.get_user_chat_history(user_id, collection_name)
        print(f"💬 Chat history: {history.get('count', 0)} messages")
        for chat in history.get('chat_history', [])[:2]:  # Show last 2
            print(f"   User: {chat.get('user_message', '')[:50]}...")
            print(f"   Bot:  {chat.get('bot_response', '')[:50]}...")
    except Exception as e:
        print(f"❌ Chat history failed: {e}")
    
    print("\n✅ Demo completed!")
    return user_id, collection_name

def interactive_chat():
    """Interactive chat session"""
    client = RAGChatbotClient()
    
    # Get collections
    try:
        collections = client.list_collections()
        if not collections:
            print("❌ No collections found. Upload some documents first!")
            return
        
        print("Available collections:")
        for i, col in enumerate(collections):
            print(f"  {i+1}. {col['name']} ({col['points_count']} documents)")
        
        choice = int(input("Select collection (number): ")) - 1
        collection_name = collections[choice]['name']
        
    except (ValueError, IndexError):
        print("❌ Invalid selection")
        return
    
    # Create or get user
    name = input("Enter your name (optional): ").strip()
    email = input("Enter your email (optional): ").strip()
    # user = client.create_user(name=user_name if user_name else None)
    user = client.create_user(name="kiran kumar", email="kiran@gmail.com")
    user_id = user["user_id"]
# Use user_id for all requests
    print('user response',user)
    # user_id = user["user_id"]
    
    print(f"\n🤖 Chat started with collection: {collection_name}")
    print("Type 'quit' to exit\n")
    
    while True:
        try:
            message = input("You: ").strip()
            if message.lower() in ['quit', 'exit', 'bye']:
                break
            
            if not message:
                continue
            
            print("🤖 Bot: ", end="")
            
            # Use streaming for better experience
            for chunk in client.stream_chat(user_id, collection_name, message):
                if 'token' in chunk:
                    print(chunk['token'], end='', flush=True)
                elif chunk.get('done'):
                    print()  # New line when done
                    break
            
        except KeyboardInterrupt:
            print("\n👋 Chat ended!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        interactive_chat()
    else:
        demo_workflow()
        
        # Ask if user wants to start interactive chat
        if input("\n🤔 Start interactive chat? (y/n): ").lower() == 'y':
            interactive_chat()