# 📄 ChatPDF – AI-Powered PDF Question Answering System

An intelligent PDF chatbot that allows users to upload documents and ask questions using **Retrieval-Augmented Generation (RAG)**, Vision AI, and OCR.

## 🚀 Project Overview

ChatPDF is an AI-powered application that understands PDF documents and generates context-aware answers based on their content.

It combines semantic search, document retrieval, Large Language Models, and visual analysis to provide accurate answers with PDF page references.

## ✨ Features

- **PDF Upload:** Upload and interact with PDF documents.
- **Text Extraction:** Extract document content page by page.
- **OCR Support:** Extract text from scanned PDF pages using Tesseract.
- **RAG Pipeline:** Retrieve relevant document chunks using FAISS vector search.
- **Semantic Search:** Find relevant information based on question meaning.
- **Vision AI:** Analyze diagrams, flowcharts, graphs, and charts.
- **Page References:** Provide relevant PDF page numbers with answers.
- **Conversation History:** Support contextual follow-up questions.
- **Interactive PDF Viewer:** Preview documents, navigate pages, and zoom.
- **AI-Powered Responses:** Generate answers using Groq LLMs.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| AI Framework | LangChain |
| LLM | Groq |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Vision AI | Groq Vision Model |
| OCR | Tesseract OCR |
| PDF Processing | PyMuPDF |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 🏗️ System Architecture

1. User uploads a PDF document.
2. PyMuPDF extracts text page by page.
3. Tesseract OCR handles pages without extractable text.
4. Text is divided into smaller chunks.
5. Sentence Transformers generate embeddings.
6. FAISS stores and retrieves relevant document chunks.
7. Retrieved content and relevant page images are passed to the AI models.
8. Groq generates a grounded response with page references.
9. The answer is displayed in the Streamlit interface.

## 📂 Project Structure

```text
ChatPDF_RAG/
│
├── app.py
├── rag.py
├── style.css
├── requirements.txt
├── packages.txt
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
└── data/
    └── sample_company_guide.pdf
```

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/srisudha853-droid/ChatPDF_RAG.git
```

**2. Navigate to the project**

```bash
cd ChatPDF_RAG
```

**3. Create a virtual environment**

```bash
py -m venv venv
```

**4. Activate the environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Configure your Groq API key**

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

**7. Run the application**

```bash
streamlit run app.py
```

## 🔐 Security

- API keys are stored in environment variables.
- `.env` is excluded from Git using `.gitignore`.
- Streamlit Cloud Secrets are used for deployment credentials.

## 🌐 Live Demo

[Open ChatPDF Application](https://chatpdf-rag-kavya.streamlit.app/)

## 👩‍💻 Developer

**Kavya Sri Sudha**

GitHub: [@srisudha853-droid](https://github.com/srisudha853-droid)

---

⭐ If you find this project interesting, consider giving the repository a star!