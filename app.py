import streamlit as st
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Customer Support Chatbot",
    page_icon="🤖",
    layout="wide"
)

# BEAUTIFUL DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1026, #17143b, #24134a);
    color: white;
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1050px;
}

.hero {
    background: linear-gradient(120deg, #6338c9, #30206e, #172b59);
    padding: 38px 25px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid #8061dc;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px rgba(100, 60, 200, 0.25);
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #e4ddff;
    font-size: 17px;
}

.info-card {
    background: #211d48;
    border: 1px solid #55428e;
    padding: 16px;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 20px;
}

h2, h3 {
    color: #d5c5ff !important;
}

.stChatMessage {
    background: #211d48;
    border: 1px solid #493777;
    border-radius: 15px;
    padding: 15px;
}

.stChatInput textarea {
    background: #211d48 !important;
    color: white !important;
}

.stChatInput {
    border-color: #8061dc !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# TITLE / WELCOME SCREEN
st.markdown("""
<div class="hero">
    <h1>🤖 AI Customer Support Chatbot</h1>
    <p>Welcome to NovaCart</p>
    <p>Your Smart Assistant for Shopping Support</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    🛍️ Order Support &nbsp; | &nbsp;
    💳 Payment Help &nbsp; | &nbsp;
    📦 Product Information &nbsp; | &nbsp;
    🔄 Returns & Refunds
</div>
""", unsafe_allow_html=True)

knowledge_folder = Path("knowledge_base")

@st.cache_data
def load_knowledge_base():
    documents = []

    for file_path in knowledge_folder.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8")

        if file_path.name == "return_refund_policy.txt":
            documents.append(content.strip())
            continue

        blocks = [
            block.strip()
            for block in content.split("\n\n")
            if block.strip()
        ]

        for block in blocks:
            if len(block) > 1000:
                lines = [
                    line.strip()
                    for line in block.splitlines()
                    if line.strip()
                ]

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
    question = user_question.lower()

    if any(word in question for word in ["return", "refund", "exchange"]):
        policy_path = knowledge_folder / "return_refund_policy.txt"
        return policy_path.read_text(encoding="utf-8").strip()

    if question.strip() in ["hello", "hi", "hey"]:
        return "Hello! Welcome to NovaCart. How can I help you today?"

    user_vector = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vector, knowledge_vectors)[0]

    best_matches = similarity.argsort()[-1:][::-1]

    relevant_context = "\n\n".join(
        knowledge_chunks[index] for index in best_matches
        if similarity[index] > 0
    )

    if not relevant_context:
        return (
            "Sorry, I couldn't find this information in our "
            "knowledge base. Please contact customer support."
        )

    if "A:" in relevant_context:
        return relevant_context.split("A:", 1)[1].strip()

    return relevant_context


st.markdown("## 💬 Chat with our AI Assistant")
st.caption("Ask us anything about orders, payments, products and more.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to NovaCart. "
                "How can I help you today?"
            )
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("✨ Ask your question here...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    response = get_response(user_input)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    st.rerun()

st.markdown("""
<div style="text-align:center; color:#aaa; padding:25px;">
    ✨ Powered by Python, Streamlit and NLP
    <br>© NovaCart
</div>
""", unsafe_allow_html=True)