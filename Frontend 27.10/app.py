import concurrent.futures
import os
import re

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import streamlit as st

# ===== 1️⃣ Load environment variables =====
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")

if not all([OPENAI_API_KEY, CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE]):
    st.error(
        "Missing one or more required environment variables: "
        "OPENAI_API_KEY, CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE."
    )
    st.stop()

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# ===== 2️⃣ Initialize embeddings + model (cache globally) =====
@st.cache_resource
def init_chatbot():
    print("🔹 Initializing DJSCE chatbot resources...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    llm = ChatOpenAI(model="gpt-4o-mini")

    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )

    vectordb = Chroma(
        collection_name="djsce_college_info",
        embedding_function=embeddings,
        client=client,
    )

    print("✅ DJSCE chatbot initialized successfully.\n")
    return llm, vectordb


llm, vectordb = init_chatbot()

# ===== 3️⃣ Streamlit UI =====
st.set_page_config(
    page_title="DJSCE College Chatbot",
    page_icon="💬",
    layout="centered",
)
st.title("💬 DJSCE College Chatbot")
st.caption(
    "Ask any question about Dwarkadas J. Sanghvi College of Engineering — "
    "Admissions, Courses, Fees, Placements, Clubs, etc."
)

# ===== 4️⃣ Response formatting helper =====
def format_response(text: str) -> str:
    """Enhance response readability using Markdown formatting."""
    text = re.sub(r"(Address:)(.*)", r"**🏫 \1**\2", text)
    text = re.sub(r"(Email:)(.*)", r"**📧 \1**\2", text)
    text = re.sub(r"(Contact Numbers?:)(.*)", r"**📞 \1**\2", text)
    text = re.sub(r"(Website:)(.*)", r"**🌐 \1**\2", text)
    text = re.sub(r"(Fax:)(.*)", r"**📠 \1**\2", text)

    text = re.sub(
        r"(Dwarkadas J\. Sanghvi College of Engineering \(DJSCE\))",
        r"**\1**",
        text,
    )
    text = re.sub(r"(^|\n)([A-Z][a-z]+:)", r"\1**\2**", text)

    text = text.replace("- ", "• ")
    text = re.sub(r"\n\s*\n", "\n\n", text.strip())

    return text


# ===== 5️⃣ Initialize chat history =====
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi 👋! How can I help you with DJSCE today?"}
    ]

for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    if role == "user":
        st.chat_message("user").markdown(content)
    else:
        st.chat_message("assistant").markdown(format_response(content))

# ===== 6️⃣ User input handling =====
if prompt := st.chat_input("Type your message here..."):
    print(f"\n👤 USER: {prompt}")

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(vectordb.similarity_search, prompt, 3)
                    retrieved_docs = future.result(timeout=10)
            except concurrent.futures.TimeoutError:
                response = "⚠️ Chroma Cloud query timed out! Try again."
                print("⏱️ Timeout while fetching from Chroma.")
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.stop()
            except Exception as e:
                response = f"⚠️ Error retrieving data: {e}"
                print(f"❌ Retrieval error: {e}")
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.stop()

            if not retrieved_docs or all(not doc.page_content.strip() for doc in retrieved_docs):
                response = "⚠️ Sorry, I don’t have that information."
                print("⚠️ No relevant context found.")
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            else:
                context = "\n\n".join(doc.page_content for doc in retrieved_docs)
                query_prompt = f"""
                You are a helpful assistant for Dwarkadas J. Sanghvi College of Engineering (DJSCE).
                Use ONLY the context below to answer the user's question.
                If a detail is missing from the context, say so clearly instead of guessing.
                Provide your answer in clean, well-formatted Markdown.

                Context:
                {context}

                Question: {prompt}

                Answer:
                """
                try:
                    llm_response = llm.invoke(query_prompt)
                    response = llm_response.content
                    print(f"🤖 GPT: {response}\n")
                except Exception as e:
                    response = f"⚠️ GPT request failed: {e}"
                    print(f"❌ GPT Error: {e}")

                formatted = format_response(response)
                st.markdown(formatted)
                st.session_state.messages.append({"role": "assistant", "content": response})