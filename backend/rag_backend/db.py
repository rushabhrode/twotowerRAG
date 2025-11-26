# backend/rag_backend/db.py
from pymongo import MongoClient
from config import MONGO_URI, MONGO_DB, MONGO_COLLECTION
import datetime

client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
collection = db[MONGO_COLLECTION]


def log_interaction(data: dict):
    """
    Store one complete RAG interaction event in MongoDB.
    """
    data["timestamp"] = datetime.datetime.utcnow()
    collection.insert_one(data)
