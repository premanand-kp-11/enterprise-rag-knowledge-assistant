import os
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pgvector import Vector
from pgvector.psycopg import register_vector
from pypdf import PdfReader
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
)
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")

if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY is missing from .env")


# --------------------------------------------------
# Initialize models and clients
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm_client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

app = FastAPI(
    title="Enterprise RAG Knowledge Assistant",
    version="0.1.0"
)


# --------------------------------------------------
# Database
# --------------------------------------------------

def get_connection():
    connection = psycopg.connect(DATABASE_URL)
    register_vector(connection)
    return connection


# --------------------------------------------------
# Document processing
# --------------------------------------------------

def extract_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))

    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages)


def split_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120
) -> list[str]:

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# Embeddings
# --------------------------------------------------

def create_embedding(text: str) -> list[float]:
    embedding = embedding_model.encode(
        text,
        normalize_embeddings=True
    )

    return np.asarray(embedding, dtype=np.float32).tolist()


# --------------------------------------------------
# Document ingestion
# --------------------------------------------------

def store_document(filename: str, text: str) -> int:

    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No readable text found in the document")

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                INSERT INTO documents (filename)
                VALUES (%s)
                RETURNING id
                """,
                (filename,)
            )

            document_id = cursor.fetchone()[0]

            for index, chunk in enumerate(chunks):

                embedding = create_embedding(chunk)

                cursor.execute(
                    """
                    INSERT INTO document_chunks
                    (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        index,
                        chunk,
                        Vector(embedding)
                    )
                )

        connection.commit()

    return document_id


# --------------------------------------------------
# Retrieval
# --------------------------------------------------

def retrieve_relevant_chunks(
    question: str,
    top_k: int = 5
):

    question_embedding = create_embedding(question)

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    d.filename,
                    c.chunk_index,
                    c.content,
                    1 - (c.embedding <=> %s) AS similarity
                FROM document_chunks c
                JOIN documents d
                    ON d.id = c.document_id
                ORDER BY c.embedding <=> %s
                LIMIT %s
                """,
                (
                    Vector(question_embedding),
                    Vector(question_embedding),
                    top_k
                )
            )

            rows = cursor.fetchall()

    return [
        {
            "filename": row[0],
            "chunk_index": row[1],
            "content": row[2],
            "similarity": float(row[3])
        }
        for row in rows
    ]


# --------------------------------------------------
# LLM generation
# --------------------------------------------------

def generate_answer(question: str, retrieved_chunks: list):

    if not retrieved_chunks:
        return "I could not find relevant information in the knowledge base."

    context = "\n\n".join(
        [
            f"[Source: {item['filename']}, chunk: {item['chunk_index']}]\n"
            f"{item['content']}"
            for item in retrieved_chunks
        ]
    )

    system_prompt = """
You are an enterprise knowledge assistant.

Answer the user's question using only the supplied document context.

Rules:
1. Do not invent facts.
2. If the context does not contain the answer, say so.
3. Cite the source filename and chunk number.
4. Clearly distinguish information found in the documents
   from information that is not available.
"""

    response = llm_client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ],
        temperature=0.1
    )

    return response.choices[0].message.content


# --------------------------------------------------
# API models
# --------------------------------------------------

class AskRequest(BaseModel):
    question: str
    top_k: int = 5


# --------------------------------------------------
# API endpoints
# --------------------------------------------------

@app.get("/health")
def health():

    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()

        return {
            "status": "healthy",
            "database": "connected",
            "embedding_model": "all-MiniLM-L6-v2",
            "llm": DEEPSEEK_MODEL
        }

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file"
        )

    upload_dir = ROOT_DIR / "backend" / "data" / "documents"
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / Path(file.filename).name

    try:
        content = await file.read()
        file_path.write_bytes(content)

        text = extract_pdf_text(file_path)

        document_id = store_document(
            file.filename,
            text
        )

        return {
            "message": "Document successfully indexed",
            "document_id": document_id,
            "filename": file.filename
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/ask")
def ask_question(request: AskRequest):

    try:
        if request.top_k < 1 or request.top_k > 10:
            raise HTTPException(
                status_code=400,
                detail="top_k must be between 1 and 10"
            )

        chunks = retrieve_relevant_chunks(
            request.question,
            request.top_k
        )

        answer = generate_answer(
            request.question,
            chunks
        )

        return {
            "question": request.question,
            "answer": answer,
            "sources": [
                {
                    "filename": item["filename"],
                    "chunk_index": item["chunk_index"],
                    "similarity": round(item["similarity"], 4)
                }
                for item in chunks
            ]
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )