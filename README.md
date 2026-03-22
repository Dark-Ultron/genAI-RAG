# GenAI Bot - Telegram Bot with RAG

A lightweight Telegram bot with Retrieval Augmented Generation (RAG) capabilities. Answer questions from a knowledge base using local LLMs.

## Features

- **RAG System**: Query a knowledge base of documents and get AI-generated answers
- **Telegram Interface**: Interact via Telegram commands
- **Source Attribution**: See which documents were used to answer
- **Conversation History**: Maintains last 3 interactions per user
- **Caching**: Avoids re-answering identical queries

## Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai/) installed and running (for local LLM)
- A Telegram bot token

## Setup

### 1. Clone and Install Dependencies

```bash
cd genai-bot
pip install -r requirements.txt
```

### 2. Set Up Telegram Bot

1. Open Telegram and message @BotFather
2. Create a new bot: `/newbot`
3. Copy the bot token

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your bot token:
# TELEGRAM_BOT_TOKEN=your_token_here
```

### 4. Download LLM Model (Ollama)

```bash
ollama pull llama3
# or: ollama pull mistral
```

### 5. Run the Bot

```bash
python app.py
```

## Usage

| Command | Description |
|---------|-------------|
| `/start` | Welcome message |
| `/help` | Show help |
| `/ask <query>` | Ask a question (e.g., `/ask What's the vacation policy?`) |
| `/image` | Upload an image for description |
| `/summarize` | Summarize recent interactions |

## Project Structure

```
genai-bot/
├── app.py                 # Main bot code
├── rag/                   # RAG system
│   ├── chunks.py         # Text chunking
│   ├── embed.py          # Embedding generation
│   ├── store.py          # Vector storage
│   ├── retrieve.py       # Retrieval logic
│   └── llm.py            # LLM integration
├── data/documents/       # Knowledge base
│   ├── 01_company_policy.md
│   ├── 02_tech_faq.md
│   └── ...
├── requirements.txt
└── .env                  # Configuration
```

## Adding Your Own Documents

Add markdown files to `data/documents/`. The bot will automatically index them on startup.

## Customization

### Change LLM Model

In `app.py`, modify:
```python
rag_pipeline = create_rag_pipeline(
    ...
    llm_model="mistral"  # or another model
)
```

### Use OpenAI Instead of Ollama

```python
from rag import create_llm_client

llm = create_llm_client(provider="openai", model="gpt-3.5-turbo")
# Set OPENAI_API_KEY in .env
```

## System Design

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Telegram   │────▶│  Bot (app.py)│────▶│ RAG Pipeline│
│    User     │◀────│              │◀────│             │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                    ┌───────────────────────────┼───────────────┐
                    │                           │               │
              ┌─────▼─────┐            ┌───────▼───────┐ ┌─────▼─────┐
              │  Retrieve │            │   LLM Client  │ │  Embedder │
              │  (top-k)  │            │   (Ollama)    │ │  (MiniLM) │
              └─────┬─────┘            └───────────────┘ └───────────┘
                    │
              ┌─────▼─────┐
              │  Vector   │
              │   Store   │
              │ (SQLite)  │
              └───────────┘
```

## Troubleshooting

### Ollama not connecting
```bash
# Ensure Ollama is running
ollama serve
# In another terminal:
ollama pull llama3
```

### No vectors found
The bot will auto-reindex on startup if the database is empty.

## License

MIT