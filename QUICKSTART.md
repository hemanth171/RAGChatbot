# 🚀 Quick Start Guide

Get your RAG chatbot running in 5 minutes!

## Prerequisites

- Python 3.8+
- pip

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Set HuggingFace Token

For better performance and higher rate limits:

```bash
cp .env.example .env
# Edit .env and add your token
```

Get a free token at: https://huggingface.co/settings/tokens

## Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## First Steps

### 1. Upload Documents

- Click **"Browse files"** in the sidebar
- Select PDF, TXT, or DOCX files
- Click **"Process Documents"**

### 2. Start Chatting

Type your question in the chat input:

```
What is machine learning?
```

### 3. Try Follow-up Questions

```
What are the types of machine learning?
Can you explain the first type?
```

## Example Documents

A sample document is included at `data/uploaded_docs/sample_document.txt`

Upload it to test the system immediately!

## Configuration

Adjust settings in the sidebar:
- **Number of retrieved chunks**: 3-7 works well for most cases
- **Temperature**: 0.7 for balanced responses
- **Model**: Try different models for different styles

## Troubleshooting

**App won't start?**
```bash
pip install --upgrade streamlit
```

**Slow responses?**
- Add your HuggingFace token
- Reduce number of retrieved chunks
- Try a smaller model

**Poor answers?**
- Check that documents were processed successfully
- Adjust retrieval settings
- Try different chunk sizes in `config.yaml`

## Next Steps

- Read the [full README](README.md) for details
- Check out the [Learning Guide](docs/LEARNING_GUIDE.md)
- Explore the [API Reference](docs/API_REFERENCE.md)

## Tips

1. **Better Documents = Better Answers**: Use clear, well-formatted documents
2. **Ask Specific Questions**: Specific queries get better responses
3. **Use Context**: Ask follow-up questions to build on previous answers
4. **Experiment**: Try different settings to see what works best

---

**Happy Chatting! 🎉**
