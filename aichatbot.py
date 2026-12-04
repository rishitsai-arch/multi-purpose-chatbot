
import streamlit as st
import tempfile
import hashlib
from urllib.parse import urlparse, parse_qs

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools import DuckDuckGoSearchRun

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_core.tools import tool


# ---------------- MODEL AND EMBEDDINGS ----------------

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"batch_size": 64}
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

search = DuckDuckGoSearchRun()


# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = [
        SystemMessage(content="""
        You are a helpful chatbot.

        Use the conversation history when it contains the answer.
        Use ask_pdf for questions about the uploaded PDF.
        Use ask_video for questions about the YouTube video.
        Use web_search for latest information.

        If a question refers to previous context, rewrite it
        into a standalone question before calling a tool.

        Do not invent information from documents or videos.
        If the retrieved context does not contain the answer,
        clearly say so.
        """)
    ]

if "pdf_retriever" not in st.session_state:
    st.session_state.pdf_retriever = None

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "video_retriever" not in st.session_state:
    st.session_state.video_retriever = None


# ---------------- COMMON FUNCTIONS ----------------

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_retriever(docs):
    chunks = splitter.split_documents(docs)

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )


def get_video_id(url):
    parsed = urlparse(url)

    if parsed.hostname in ["youtu.be", "www.youtu.be"]:
        return parsed.path.strip("/")

    if parsed.hostname and "youtube.com" in parsed.hostname:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]

        if parsed.path.startswith(("/embed/", "/shorts/")):
            return parsed.path.split("/")[2]

    return None


# ---------------- PDF UPLOAD ----------------

st.sidebar.header("Upload your sources")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF whenever you want",
    type=["pdf"]
)

if uploaded_pdf is not None:

    pdf_bytes = uploaded_pdf.getvalue()
    current_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if current_hash != st.session_state.pdf_hash:

        with st.spinner("Processing your PDF..."):

            with tempfile.NamedTemporaryFile(
                suffix=".pdf", delete=False
            ) as temp:
                temp.write(pdf_bytes)
                pdf_path = temp.name

            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            st.session_state.pdf_retriever = create_retriever(docs)
            st.session_state.pdf_hash = current_hash

        st.sidebar.success("PDF ready!")

if st.session_state.pdf_retriever is not None:
    st.sidebar.caption("PDF: Loaded")


# ---------------- YOUTUBE INPUT ----------------

video_url = st.sidebar.text_input("YouTube video URL")

if st.sidebar.button("Load video"):

    vid_id = get_video_id(video_url)

    if not vid_id:
        st.sidebar.error("Invalid YouTube URL")

    else:
        try:
            with st.spinner("Processing video transcript..."):

                transcript_list = YouTubeTranscriptApi().fetch(
                    vid_id, languages=["en"]
                ).to_raw_data()

                transcript = " ".join(
                    chunk["text"] for chunk in transcript_list
                )

                from langchain_core.documents import Document

                docs = [Document(page_content=transcript)]

                st.session_state.video_retriever = create_retriever(docs)

            st.sidebar.success("Video ready!")

        except TranscriptsDisabled:
            st.sidebar.error("Transcript is disabled for this video.")

        except Exception as e:
            st.sidebar.error(f"Could not load video: {e}")

if st.session_state.video_retriever is not None:
    st.sidebar.caption("Video: Loaded")


# ---------------- TOOLS ----------------

@tool
def ask_pdf(question: str) -> str:
    """Use this tool to answer questions about the currently uploaded PDF."""

    retriever = st.session_state.pdf_retriever

    if retriever is None:
        return "No PDF has been uploaded."

    docs = retriever.invoke(question)
    context = format_docs(docs)

    response = model.invoke([
        SystemMessage(content="""
        Answer only using the provided PDF context.
        If the answer is not present, say that it is not
        available in the uploaded PDF.
        """),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")
    ])

    return response.content


@tool
def ask_video(question: str) -> str:
    """Use this tool to answer questions about the loaded YouTube video."""

    retriever = st.session_state.video_retriever

    if retriever is None:
        return "No YouTube video has been loaded."

    docs = retriever.invoke(question)
    context = format_docs(docs)

    response = model.invoke([
        SystemMessage(content="""
        Answer only using the provided video transcript.
        If the answer is not present, say that it is not
        available in the video transcript.
        """),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")
    ])

    return response.content


@tool
def web_search(question: str) -> str:
    """Use this tool for latest information and web searches."""

    try:
        return search.invoke(question)
    except Exception:
        return "Web search failed. Please try again."


# ---------------- TOOL BINDING ----------------

def get_available_tools():

    available_tools = [web_search]

    if st.session_state.pdf_retriever is not None:
        available_tools.append(ask_pdf)

    if st.session_state.video_retriever is not None:
        available_tools.append(ask_video)

    return available_tools


# ---------------- CHATBOT UI ----------------

st.title("My AI Chatbot")

for msg in st.session_state.history[1:]:

    if isinstance(msg, HumanMessage):
        role = "user"

    elif isinstance(msg, AIMessage):
        role = "assistant"

    else:
        continue

    if msg.content:
        with st.chat_message(role):
            st.write(msg.content)


user_input = st.chat_input("Ask me anything...")


# ---------------- CHAT AND TOOL LOOP ----------------

if user_input:

    st.session_state.history.append(
        HumanMessage(content=user_input)
    )

    with st.chat_message("user"):
        st.write(user_input)

    tools = get_available_tools()

    tools_dict = {
        tool_obj.name: tool_obj
        for tool_obj in tools
    }

    model_with_tools = model.bind_tools(tools)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            ai_msg = model_with_tools.invoke(
                st.session_state.history
            )

            st.session_state.history.append(ai_msg)

            while ai_msg.tool_calls:

                for call in ai_msg.tool_calls:

                    result = tools_dict[call["name"]].invoke(
                        call["args"]
                    )

                    st.session_state.history.append(
                        ToolMessage(
                            content=result,
                            tool_call_id=call["id"]
                        )
                    )

                ai_msg = model_with_tools.invoke(
                    st.session_state.history
                )

                st.session_state.history.append(ai_msg)

            st.write(ai_msg.content)
