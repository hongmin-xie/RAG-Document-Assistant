
from langchain_chroma import Chroma
from ollama import Client

from src.ingestion import (
    CHROMA_DIR,
    COLLECTION_NAME,
    load_embeddings
)


# Configuration du modèle

LLM_MODEL = "qwen3:0.6b"


# Initialisation du système RAG

class RAGAssistant:

    def __init__(self):

        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
            embedding_function=load_embeddings(),
            create_collection_if_not_exists=False
        )

        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 5}
        )

        self.client = Client(
            host="http://localhost:11434"
        )


    # Recherche documentaire et génération de la réponse

    def ask(self, question):

        docs = self.retriever.invoke(question)

        if not docs:
            return "Aucun passage pertinent trouvé.", []

        context = "\n\n".join(
            f"Source : {doc.metadata['source']} "
            f"- Page {doc.metadata['page']}\n"
            f"{doc.page_content}"
            for doc in docs
        )

        prompt = f"""
        Tu es un assistant d'analyse documentaire.

        Réponds en français uniquement à partir du contexte.
        N'invente aucun chiffre ni aucune information.
        Si l'information est absente, indique-le clairement.

        Contexte :
        {context}

        Question :
        {question}
        """

        response = self.client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            think=False,
            options={"temperature": 0.1}
        )

        sources = sorted({
            f"{doc.metadata['source']} - Page {doc.metadata['page']}"
            for doc in docs
        })

        return response.message.content, sources
