
import streamlit as st

from src.rag import RAGAssistant, LLM_MODEL


# Configuration de l'application

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="centered"
)


# Initialisation de l'assistant

@st.cache_resource
def load_assistant():
    return RAGAssistant()


assistant = load_assistant()


# Interface utilisateur

st.title("RAG Document Assistant")

st.caption(
    "Assistant IA pour l'analyse de rapports financiers"
)

col1, col2, col3 = st.columns(3)

col1.metric("Documents", 1)
col2.metric("Pages", 20)
col3.metric("Chunks", 85)


# Configuration latérale

st.sidebar.header("Configuration")

st.sidebar.write("Corpus : L'Oréal 2025")
st.sidebar.write("Base vectorielle : ChromaDB")
st.sidebar.write(f"LLM : {LLM_MODEL}")
st.sidebar.write("Mode : Local")

st.sidebar.caption(
    "Les réponses générées doivent être vérifiées "
    "à partir des documents sources."
)


# Historique des échanges

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("Sources retrouvées"):
                for source in message["sources"]:
                    st.write(source)


# Traitement des questions

question = st.chat_input(
    "Posez votre question sur le rapport..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Recherche et génération en cours..."):

            answer, sources = assistant.ask(question)

            st.markdown(answer)

            with st.expander("Sources retrouvées"):
                for source in sources:
                    st.write(source)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
