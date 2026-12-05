
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


# Configuration du projet

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
CHROMA_DIR = ROOT_DIR / "chroma_db"

COLLECTION_NAME = "loreal_finance"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# Nettoyage du texte

def clean_text(text):

    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# Chargement des documents PDF

def load_documents():

    documents = []

    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):

        reader = PdfReader(str(pdf_path))

        for i, page in enumerate(reader.pages):

            text = clean_text(page.extract_text() or "")

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": i + 1
                        }
                    )
                )

    return documents


# Segmentation des documents

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        add_start_index=True
    )

    return splitter.split_documents(documents)


# Initialisation du modèle d'embedding

def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# Construction de la base vectorielle

def build_vector_store(chunks):

    embeddings = load_embeddings()

    texts = [chunk.page_content for chunk in chunks]

    vectors = embeddings.embed_documents(texts)

    ids = [
        f"chunk_{i:03d}"
        for i in range(1, len(chunks) + 1)
    ]

    metadatas = [
        {**chunk.metadata, "chunk_id": chunk_id}
        for chunk, chunk_id in zip(chunks, ids)
    ]

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {"space": "cosine"}
        }
    )

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas
    )

    obsolete_ids = set(collection.get()["ids"]) - set(ids)

    if obsolete_ids:
        collection.delete(ids=list(obsolete_ids))

    return collection.count()


# Exécution du pipeline d'ingestion

def main():

    documents = load_documents()

    if not documents:
        raise ValueError(
            "Aucun document PDF exploitable dans data/raw."
        )

    chunks = split_documents(documents)

    count = build_vector_store(chunks)

    print(f"Pages chargées : {len(documents)}")
    print(f"Chunks générés : {len(chunks)}")
    print(f"Vecteurs indexés : {count}")
    print("Indexation terminée.")


if __name__ == "__main__":
    main()
