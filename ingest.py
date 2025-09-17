import json
import os
from uuid import uuid4
from dotenv import load_dotenv
from weaviate import WeaviateClient
from weaviate.connect import ConnectionParams
from weaviate.collections.classes.config import Configure, Property, DataType

load_dotenv()

# Connect to local Weaviate (v4 API)
client = WeaviateClient(
    connection_params=ConnectionParams.from_url("http://localhost:8080", 50051)
)
client.connect()

collection_name = "AUSTRACRule"
existing = client.collections.list_all()  # list of strings
if collection_name not in existing:
    client.collections.create(
        name=collection_name,
        properties=[
            Property(name="title", data_type=DataType.TEXT),
            Property(name="section", data_type=DataType.TEXT),
            Property(name="link", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.text2vec_transformers()  # Local embedding
    )

# Get collection
collection = client.collections.get(collection_name)

# Insert FAQ answer"
collection.data.insert({
    "title": "About AUSTRAC",
    "section": "AUSTRAC (Australian Transaction Reports and Analysis Centre) is Australia’s anti-money laundering and counter-terrorism financing regulator and financial intelligence unit. AUSTRAC collects, analyzes, and shares financial intelligence to detect and prevent financial crime and protect the Australian community.",
    "link": "https://www.austrac.gov.au/about-us/austrac-overview"
})

# Insert real data from output.json
with open("data/output.json") as f:
    data = json.load(f)

for item in data:
    collection.data.insert({
        "title": item["title"],
        "section": item["section"],
        "link": item["link"]
    })

client.close()


