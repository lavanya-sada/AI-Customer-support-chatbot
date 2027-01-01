import streamlit as st
import requests
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Customer Support Chatbot")

st.title("🤖 AI Customer Support Chatbot")
st.write("Welcome to Lavanya Shopping Store!")

knowledge_folder = Path("knowledge_base")


@st.cache_data
def load_knowledge_base():
    documents = []

    for file_path in knowledge_folder.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8")

        # Keep FAQ question-answer pairs and document paragraphs together
        blocks = [block.strip() for block in content.split("\n\n") if block.strip()]

        for block in blocks:
            if len(block) > 1000:
                lines = [line.strip() for line in block.splitlines() if line.strip()]
                for i in range(0, len(lines), 4):
                    chunk = "\n".join(lines[i:i + 4])
                    if chunk:
                        documents.append(chunk)
            else:
                documents.append(block)

    return documents


knowledge_chunks = load_knowledge_base()

if not knowledge_chunks:
    st.error("Knowledge base documents were not found.")
    st.stop()

vectorizer = TfidfVectorizer()
knowledge_vectors = vectorizer.fit_transform(knowledge_chunks)


def get_response(user_question):
    if user_question.lower().strip() in ["hello", "hi", "hey"]:
        return "Hello! Welcome to Lavanya Shopping Store. How can I help you today?"
    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vector, knowledge_vectors)[0]

    best_matches = similarity.argsort()[-3:][::-1]

    relevant_context = "\n\n".join(
        knowledge_chunks[index] for index in best_matches
        if similarity[index] > 0
    )

    if not relevant_context:
        return (
            "Sorry, I couldn't find this information in our "
            "knowledge base. Please contact customer support."
        )

    prompt = f"""
You are a helpful customer support assistant for Lavanya Shopping Store.

Answer the customer's question using only the relevant information below.
Do not invent policies, prices, or details.
If the information is insufficient, politely say that you don't have enough information.
Keep your answer clear and simple.

Knowledge base information:
{relevant_context}

Customer question: {user_question}

Answer:
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()
        return response.json()["response"].strip()

    except requests.exceptions.RequestException:
        return (
            "Sorry, the AI service is not responding. "
            "Please make sure Ollama is running."
        )


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to Lavanya Shopping Store. "
                "How can I help you today?"
            )
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("Ask your question...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    response = get_response(user_input)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    st.rerun()