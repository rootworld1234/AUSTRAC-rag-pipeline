import os
from dotenv import load_dotenv
from langchain.schema import HumanMessage

from weaviate import WeaviateClient
from weaviate.connect import ConnectionParams

from langchain_openai import AzureChatOpenAI  # Updated as per latest LangChain warning

# Load environment variables from .env
load_dotenv()

# Azure OpenAI settings
AZURE_DEPLOYMENT = os.getenv("AZURE_DEPLOYMENT", "gpt-4o-sandbox-deployment")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_VERSION = os.getenv("AZURE_OPENAI_VERSION", "2024-12-01-preview")

# Connect to Weaviate locally
client = WeaviateClient(
    connection_params=ConnectionParams.from_url("http://localhost:8080", grpc_port=50051)
)
client.connect()

def query_weaviate(query_text):
    try:
        collection = client.collections.get("AUSTRACRule")

        # Use near_text for semantic similarity
        results = collection.query.near_text(query_text, limit=5)
        docs = results.objects

        if not docs:
            print("️ No semantic matches found for:", query_text)
            # Optional BM25 fallback
            results = collection.query.bm25(query=query_text, limit=3)
            docs = results.objects

        return docs

    except Exception as e:
        print(" Weaviate query error:", str(e))
        return []

def get_answer_with_context(query):
    docs = query_weaviate(query)

    if not docs:
        return (
            "Sorry, I couldn’t find anything relevant in the AUSTRAC rules for your query.",
            "No relevant documents found."
        )

    # Compose context from matched documents
    context = "\n\n".join(
        [f"[{doc.properties['title']}] {doc.properties['section']}\n(Source: {doc.properties['link']})"
         for doc in docs]
    )

    prompt = f"""You are an AUSTRAC compliance assistant. Answer the following user query using only the context provided below. Always cite the section title and include source links when possible.

Context:
{context}

User Query: {query}

Answer:"""

    try:
        llm = AzureChatOpenAI(
            openai_api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_VERSION,
            deployment_name=AZURE_DEPLOYMENT,
            temperature=0,
            model="gpt-4o",
        )

        messages = [HumanMessage(content=prompt)]
        response = llm.invoke(messages)

        return response.content.strip(), context

    except Exception as e:
        print(" GPT-4 response error:", str(e))
        return (
            "Sorry, an internal error occurred while generating the answer.",
            context,
        )
