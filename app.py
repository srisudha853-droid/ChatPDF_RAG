import base64
import html
from pathlib import Path

import fitz  # PyMuPDF
import streamlit as st

from rag import process_pdf, answer_question

st.set_page_config(page_title="ChatPDF - AI PDF Assistant", page_icon="📄", layout="wide")

css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

DEFAULTS = {"vectorstore": None, "chat_history": [], "processed_file": "",
            "pdf_bytes": None, "total_chunks": 0, "page": 1, "uploader_key": 0}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
state = st.session_state


def new_document():
    """Clear the current document and conversation."""
    next_key = state.uploader_key + 1
    for key, value in DEFAULTS.items():
        state[key] = value
    state.chat_history = []
    state.uploader_key = next_key


def turn_page(step):
    state.page += step


@st.cache_data(max_entries=1)
def page_count(pdf_bytes):
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return doc.page_count


@st.cache_data(max_entries=30)
def render_page(pdf_bytes, number):
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pixmap = doc[number - 1].get_pixmap(matrix=fitz.Matrix(2, 2))
        return base64.b64encode(pixmap.tobytes("png")).decode()


def brand():
    st.markdown('<div class="brand"><span class="logo">📄</span>ChatPDF</div>',
                unsafe_allow_html=True)


def landing():
    brand()
    st.markdown(
        '<div class="hero">'
        '<p class="tagline">Your documents. Your knowledge. One intelligent conversation.</p>'
        '<h1>Chat with your documents.</h1>'
        '<p>Upload a PDF, then ask questions about its contents in plain language.</p>'
        '</div>', unsafe_allow_html=True)

    _, centre, _ = st.columns([1, 3, 1])
    with centre, st.container(border=True, key="upload_card"):
        st.markdown(
            '<div class="drop"><div class="drop-icon">📄</div>'
            '<h2>Drop your PDF here</h2><p>or browse files from your device</p></div>',
            unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose a PDF file", type=["pdf"],
                                    label_visibility="collapsed",
                                    key=f"pdf_{state.uploader_key}")
        if uploaded is None:
            return

        size = uploaded.size / 1024
        size_text = f"{size / 1024:.1f} MB" if size >= 1024 else f"{size:.0f} KB"
        st.markdown(
            f'<div class="file"><b>{html.escape(uploaded.name)}</b>'
            f'<span>{size_text}, ready to process</span></div>',
            unsafe_allow_html=True)

        if st.button("Process PDF", type="primary", use_container_width=True):
            with st.spinner("Reading and processing your PDF..."):
                try:
                    data = uploaded.getvalue()
                    vectorstore, total_chunks = process_pdf(data)
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
                    return
            state.vectorstore = vectorstore
            state.total_chunks = total_chunks
            state.pdf_bytes = data
            state.processed_file = uploaded.name
            state.chat_history = []
            state.page = 1
            st.rerun()


def viewer():
    st.markdown(
        f'<h3 class="filename">{html.escape(state.processed_file)}</h3>',
        unsafe_allow_html=True
    )

    try:
        total = page_count(state.pdf_bytes)

        # Page navigation layout
        prev, page_col, nxt, zoom_col = st.columns(
            [1, 3, 1, 3],
            vertical_alignment="center"
        )

        # Previous page button
        prev.button(
            "‹",
            on_click=turn_page,
            args=(-1,),
            disabled=state.page <= 1,
            help="Previous page"
        )

        # Direct page selection
        selected_page = page_col.number_input(
            "Go to page",
            min_value=1,
            max_value=total,
            value=state.page,
            step=1,
            label_visibility="collapsed"
        )

        if selected_page != state.page:
            state.page = int(selected_page)
            st.rerun()

        # Next page button
        nxt.button(
            "›",
            on_click=turn_page,
            args=(1,),
            disabled=state.page >= total,
            help="Next page"
        )

        # Zoom control
        zoom = zoom_col.select_slider(
            "Zoom",
            [75, 100, 125, 150, 200],
            value=100,
            format_func=lambda z: f"{z}%",
            label_visibility="collapsed"
        )

        # Display selected PDF page
        image = render_page(
            state.pdf_bytes,
            state.page
        )

        st.markdown(
            f'<div class="page-view">'
            f'<img style="width:{zoom}%" '
            f'alt="PDF page {state.page}" '
            f'src="data:image/png;base64,{image}">'
            f'</div>',
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error(f"Could not display this PDF: {e}")


def chat():
    st.markdown("### AI Document Assistant")
    messages = st.container(height=560, border=False, key="messages")
    question = st.chat_input("Ask a question about your PDF...")

    with messages:
        with st.chat_message("assistant", avatar="✨"):
            st.write("Your document is ready. What would you like to know about it?")
        for item in state.chat_history:
            with st.chat_message("user", avatar="👤"):
                st.write(item["question"])
            with st.chat_message("assistant", avatar="✨"):
                st.write(item["answer"])

        if question:
            with st.chat_message("user", avatar="👤"):
                st.write(question)
            with st.chat_message("assistant", avatar="✨"):
                with st.spinner("Generating answer..."):
                    try:
                        answer = answer_question(
    state.vectorstore,
    question,
    state.chat_history
)
                        st.write(answer)
                        state.chat_history.append({"question": question, "answer": answer})
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")


def workspace():
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        brand()
    right.button("Upload new PDF", on_click=new_document, use_container_width=True)
    st.caption(f"Processed into {state.total_chunks} searchable chunks")

    with st.container(key="workspace"):
        pdf_col, chat_col = st.columns(2, gap="medium")
        with pdf_col, st.container(border=True, key="viewer_panel"):
            viewer()
        with chat_col, st.container(border=True, key="chat_panel"):
            chat()


if state.vectorstore is None:
    landing()
else:
    workspace()