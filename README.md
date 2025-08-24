# Vector Store In-Memory RAG System

A LangChain-based Retrieval-Augmented Generation (RAG) system that processes PDF documents, creates vector embeddings, and enables question-answering using local LLM models.

## Overview

This project demonstrates how to:
- Load and process PDF documents using LangChain
- Create vector embeddings using Ollama embeddings
- Store vectors in FAISS (Facebook AI Similarity Search) for efficient retrieval
- Build a retrieval chain for question-answering
- Use local LLM models (Llama3) via Ollama for response generation

## Features

- **PDF Processing**: Automatically loads and splits PDF documents into manageable chunks
- **Vector Embeddings**: Creates embeddings using Ollama's Llama3 model
- **In-Memory Vector Store**: Uses FAISS for fast similarity search and retrieval
- **Persistent Storage**: Saves vector index to disk for reuse
- **Question Answering**: Implements RAG pattern for document-based Q&A
- **Local LLM**: Uses Ollama for privacy-focused, local language model inference

## Prerequisites

- Python 3.13
- Ollama installed and running locally
- Llama3 model pulled in Ollama
- Google API key (for optional Google embeddings)

### Install Ollama

```bash
# macOS
brew install ollama

# Start Ollama service
ollama serve

# Pull Llama3 model
ollama pull llama3
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd vectorstore_in_memory
```

2. Install dependencies using Pipenv:
```bash
pip install pipenv
pipenv install
```

3. Activate the virtual environment:
```bash
pipenv shell
```

4. Set up environment variables (optional):
```bash
export GOOGLE_API_KEY="your_google_api_key_here"
```

## Usage

1. Place your PDF file in the project directory or update the `pdf_path` variable in `main.py`

2. Run the application:
```bash
python main.py
```

The script will:
- Load the PDF document
- Split it into chunks
- Create vector embeddings
- Save the FAISS index to `faiss_index_react_paper/`
- Load the saved index
- Process a sample query about the document content
- Display the AI-generated response

## Project Structure

```
vectorstore_in_memory/
├── main.py                    # Main application script
├── 2210.03629v3.pdf          # Sample PDF document (ReAct paper)
├── faiss_index_react_paper/   # FAISS vector store directory
│   ├── index.faiss           # FAISS index file
│   └── index.pkl             # Metadata pickle file
├── Pipfile                   # Python dependencies
├── Pipfile.lock             # Locked dependency versions
├── .env                     # Environment variables
└── README.md                # This file
```

## Configuration

### Text Splitting
- **Chunk Size**: 1000 characters
- **Chunk Overlap**: 30 characters  
- **Separator**: Newline character

### Models
- **Embedding Model**: Ollama Llama3
- **LLM Model**: Ollama Llama3
- **Vector Store**: FAISS (CPU version)

## Customization

### Change PDF Document
Update the `pdf_path` variable in `main.py`:
```python
pdf_path = "path/to/your/document.pdf"
```

### Modify Query
Change the input query in the retrieval chain:
```python
res = retrieval_chain.invoke({"input": "Your custom question here"})
```

### Adjust Chunk Parameters
Modify text splitting parameters:
```python
text_splitter = CharacterTextSplitter(
    chunk_size=1500,      # Increase for larger chunks
    chunk_overlap=50,     # Increase for more overlap
    separator="\n"
)
```

### Switch Embedding Models
Replace Ollama embeddings with Google embeddings:
```python
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=googleApiKey
)
```

## Dependencies

- **langchain**: Core LangChain framework
- **langchain-community**: Community integrations
- **langchain-ollama**: Ollama integration
- **langchain-google-genai**: Google Generative AI integration
- **pypdf**: PDF processing
- **faiss-cpu**: Vector similarity search
- **langchainhub**: LangChain prompt hub

## Performance Notes

- FAISS provides fast in-memory vector search
- Vector index is saved to disk and can be reloaded quickly
- Ollama models run locally, ensuring data privacy
- CPU-based FAISS is used for broader compatibility

## Troubleshooting

### Ollama Connection Issues
- Ensure Ollama service is running: `ollama serve`
- Check if Llama3 model is available: `ollama list`

### Memory Issues
- Reduce chunk size if processing large documents
- Consider using smaller embedding models

### Performance Optimization
- Use GPU-enabled FAISS for larger datasets
- Implement batch processing for multiple documents
- Cache embeddings for frequently accessed content

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Built with [LangChain](https://python.langchain.com/)
- Uses [FAISS](https://github.com/facebookresearch/faiss) for vector search
- Powered by [Ollama](https://ollama.ai/) for local LLM inference
- PDF processing via [PyPDF](https://pypdf.readthedocs.io/)
