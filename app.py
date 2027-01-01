import streamlit as st
import requests
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Customer Support Chatbot")

st.title("🤖 AI Customer Support Chatbot")
st.write("Welcome to Lavanya Shopping Store!")

faq_path = Path("knowledge_base/faq.txt")

def load_faq():
    faqs = []
    question = None

    with open(faq_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line.startswith("Q:"):
                question = line[2:].strip()

            elif line.startswith("A:") and question:
                answer = line[2:].strip()
                faqs.append((question, answer))
                question = None

    return faqs
knowledge_folder = Path("knowledge_base")

def load_knowledge_base():
    documents = []

    for file_path in knowledge_folder.glob("*.txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
            documents.append(content)

    return "\n\n".join(documents)

knowledge_base = load_knowledge_base()

faq_path = knowledge_folder / "faq.txt"

def load_faq():
    faqs = []
    question = None

    with open(faq_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line.startswith("Q:"):
                question = line[2:].strip()

            elif line.startswith("A:") and question:
                answer = line[2:].strip()
                faqs.append((question, answer))
                question = None

    return faqs

faqs = load_faq()
questions = [item[0] for item in faqs]
answers = [item[1] for item in faqs]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)

def get_response(user_question):
    user_vector = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score < 0.15:
        return "Sorry, I couldn't find this information in our knowledge base. Please contact customer support."

    context = f"""
    Relevant customer support information:
    Question: {questions[best_match]}
    Answer: {answers[best_match]}
    """

    prompt = f"""
    You are a helpful customer support assistant for Lavanya Shopping Store.

    Answer the customer's question using only the information below.
    Do not invent policies, prices, or details.
    If the information is insufficient, politely say that you don't have enough information.

    {context}

    Customer question: {user_question}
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
        return "Sorry, the AI service is not responding. Please make sure Ollama is running."

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Welcome to Lavanya Shopping Store. How can I help you today?"}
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