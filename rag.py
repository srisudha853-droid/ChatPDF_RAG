import os
import streamlit as st
import re
import fitz
import pytesseract
import base64
import platform
from groq import Groq

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# Tesseract installation path
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

load_dotenv()

# Load Groq API key from Streamlit Cloud Secrets
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass


# 1. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 2. Extract text and images page by page
def process_pdf(pdf_bytes):

    documents = []
    page_texts = []
    page_images = []

    pdf = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:
        for page_number, page in enumerate(pdf, start=1):

            # First try normal text extraction
            page_text = page.get_text("text")

            # If no text is found, use OCR
            if not page_text.strip():

                ocr_pix = page.get_pixmap(dpi=300)
                image = ocr_pix.pil_image()

                page_text = pytesseract.image_to_string(image)

            # Extract page image for future Vision AI
            image_pix = page.get_pixmap(
                dpi=120,
                alpha=False
            )

            image_bytes = image_pix.tobytes("jpeg")

            page_images.append({
                "page": page_number,
                "image_bytes": image_bytes
            })

            # Store original page text
            page_texts.append({
                "page": page_number,
                "text": page_text
            })

            # Store readable page content
            if page_text.strip():

                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "page": page_number
                        }
                    )
                )

    finally:
        pdf.close()

    if not documents:
        raise ValueError(
            "No readable text found. This PDF may require OCR."
        )

    # 3. Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = text_splitter.split_documents(documents)

    # 4. Create FAISS vector database
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Store additional document information
    vectorstore._all_chunks = chunks
    vectorstore._page_texts = page_texts
    vectorstore._page_images = page_images

    return vectorstore, len(chunks)
# Vision AI: Analyze PDF page images
def analyze_pdf_images(vectorstore, page_numbers, question):

    client = Groq()

    image_contents = []

    # Select up to 3 relevant PDF pages
    selected_pages = list(dict.fromkeys(page_numbers))[:3]

    for page_number in selected_pages:

        for item in vectorstore._page_images:

            if item["page"] == page_number:

                base64_image = base64.b64encode(
                    item["image_bytes"]
                ).decode("utf-8")

                image_contents.append({
                    "type": "text",
                    "text": f"PDF Page {page_number}:"
                })

                image_contents.append({
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            f"data:image/jpeg;base64,{base64_image}"
                        )
                    }
                })

                break

    if not image_contents:
        return ""

    prompt = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"""
Analyze the provided PDF page images in relation to this question:

{question}

Identify relevant diagrams, flowcharts, graphs, charts,
labels, components, connections and visual information.

Describe only what is actually visible.
Do not invent missing information.
Include the PDF page number in your description.
"""
            },
            *image_contents
        ]
    }

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[prompt],
        temperature=0,
        max_completion_tokens=1200
    )

    return response.choices[0].message.content or ""


# 5. Hybrid retrieval
def retrieve_context(vectorstore, question):

    # Semantic search
    semantic_results = vectorstore.similarity_search(
        question,
        k=8
    )

    # Keyword search
    query_words = set(
        re.findall(
            r"[a-zA-Z0-9]+",
            question.lower()
        )
    )

    stop_words = {
        "what", "is", "the", "a", "an", "in",
        "on", "of", "to", "and", "which", "where",
        "how", "does", "do", "explain", "tell",
        "me", "about", "can", "you", "please"
    }

    query_words -= stop_words

    keyword_results = []

    for doc in vectorstore._all_chunks:

        content = doc.page_content.lower()

        words = set(
            re.findall(
                r"[a-zA-Z0-9]+",
                content
            )
        )

        score = len(query_words.intersection(words))

        if query_words:
            score += 3 * sum(
                1 for word in query_words
                if re.search(
                    rf"\b{re.escape(word)}\b",
                    content
                )
            )

        if score > 0:
            keyword_results.append((score, doc))

    keyword_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Combine semantic and keyword results
    combined = []
    seen = set()

    for doc in semantic_results:

        key = (
            doc.metadata.get("page"),
            doc.page_content
        )

        if key not in seen:
            combined.append(doc)
            seen.add(key)

    for score, doc in keyword_results[:5]:

        key = (
            doc.metadata.get("page"),
            doc.page_content
        )

        if key not in seen:
            combined.append(doc)
            seen.add(key)

    return combined[:10]


# 6. Find exact PDF pages containing a step number
def find_step_pages(vectorstore, question):

    match = re.search(
        r"\bstep\s*(\d+)\b",
        question,
        re.IGNORECASE
    )

    if not match:
        return None

    step_number = match.group(1)

    matching_pages = []

    for item in vectorstore._page_texts:

        normalized_text = re.sub(
            r"\s+",
            " ",
            item["text"].lower()
        )

        pattern = rf"\bstep\s*{step_number}\b"

        if re.search(pattern, normalized_text):
            matching_pages.append(item["page"])

    return matching_pages


     
# 7. Generate a grounded answer
def answer_question(vectorstore, question, chat_history=None):

    if chat_history is None:
        chat_history = []

    # Handle direct page-number questions
    if re.search(
        r"\b(which|what)\s+page\b|\bpage\s+number\b",
        question,
        re.IGNORECASE
    ):

        pages = find_step_pages(vectorstore, question)

        if pages is not None:

            step_match = re.search(
                r"\bstep\s*(\d+)\b",
                question,
                re.IGNORECASE
            )

            step_number = step_match.group(1)

            if pages:
                page_list = ", ".join(map(str, pages))

                return (
                    f"Step {step_number} appears on "
                    f"PDF page(s): {page_list}."
                )

            return (
                f"I could not find Step {step_number} "
                "in the PDF."
            )

    # Identify the original topic for follow-up questions
    followup_patterns = (
        r"\b(2\s*[- ]?mark|short|shorter|brief|"
        r"in telugu|telugu|translate|simplify|"
        r"simple|make it|in english)\b"
    )

    retrieval_question = question

    if chat_history and re.search(
        followup_patterns,
        question,
        re.IGNORECASE
    ):

        for item in reversed(chat_history):

            previous_question = item.get("question", "")

            if previous_question and not re.search(
                followup_patterns,
                previous_question,
                re.IGNORECASE
            ):
                retrieval_question = (
                    previous_question + " " + question
                )
                break

    # Retrieve relevant text from PDF
    results = retrieve_context(
        vectorstore,
        retrieval_question
    )

    if not results:
        return "This information is not available in the PDF."

    # Prepare text context
    context_parts = []

    for doc in results:

        page_number = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"[PDF Page {page_number}]\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # Get relevant PDF page numbers
    relevant_pages = list(dict.fromkeys(
        doc.metadata["page"]
        for doc in results
        if doc.metadata.get("page") is not None
    ))[:3]

    # Analyze relevant PDF page images using Vision AI
    vision_context = ""

    try:
        vision_context = analyze_pdf_images(
            vectorstore,
            relevant_pages,
            retrieval_question
        )

    except Exception as e:
        print(f"Vision AI analysis failed: {e}")

    # Initialize Groq text model
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )

    # Convert previous conversation into readable text
    history_text = ""

    for item in chat_history:

        history_text += (
            f"\nUser: {item['question']}"
            f"\nAssistant: {item['answer']}\n"
        )

    # Create grounded prompt
    prompt = f"""
You are ChatPDF, a document-grounded AI assistant.

STRICT RULES:

1. Answer using ONLY the provided PDF text and visual analysis.
2. Never invent information.
3. Never invent page numbers.
4. Use visual analysis only for details actually visible in the PDF.
5. If text and visual information disagree, do not guess.
6. If information is unavailable, say:
   "This information is not available in the PDF."
7. Include relevant PDF page numbers when available.

PREVIOUS CONVERSATION:
{history_text}

PDF TEXT CONTEXT:
{context}

VISION AI ANALYSIS:
{vision_context}

CURRENT USER QUESTION:
{question}

INSTRUCTIONS:

- Understand follow-up questions using conversation history.
- For a 2-mark answer, give a short and direct answer.
- For a 5-mark answer, provide a detailed but focused answer.
- If the user asks for Telugu, answer in Telugu.
- If the user asks to simplify or shorten, preserve the original topic.
- Explain diagram components and connections when relevant.
- Use only information supported by the PDF.

ANSWER:
"""

    # Generate answer
    response = llm.invoke(prompt)

    answer = response.content

    if answer is None:
        return "I couldn't generate an answer for this question."

    return str(answer)
