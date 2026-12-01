
import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(override=True)

mongo_uri = os.getenv("MONGODB_URI")
database_name = os.getenv("DATABASE_NAME", "genai_monitoring")

if not mongo_uri:
    raise ValueError("MONGODB_URI is missing from .env")

client = MongoClient(
    mongo_uri,
    serverSelectionTimeoutMS=3000,
    connectTimeoutMS=3000,
    socketTimeoutMS=5000,
    retryWrites=True
)

db = client[database_name]
collection = db["llm_logs"]


def test_connection():
    client.admin.command("ping")
    print("MongoDB connected successfully")


if __name__ == "__main__":
    test_connection()
