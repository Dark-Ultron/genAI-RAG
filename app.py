"""
GenAI Bot - Telegram bot with Mini-RAG capabilities
"""
import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from rag import create_rag_pipeline

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Global RAG pipeline (initialized in main)
rag_pipeline = None

# User session storage: {user_id: {"history": [(query, answer), ...], "last_image": ...}}
user_sessions = {}


def get_user_session(user_id: int) -> dict:
    """Get or create user session"""
    if user_id not in user_sessions:
        user_sessions[user_id] = {
            "history": [],  # List of (query, answer) tuples
            "last_image": None  # Last image data
        }
    return user_sessions[user_id]


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command"""
    await update.message.reply_text(
        "👋 Welcome to GenAI Bot!\n\n"
        "I can help you with:\n"
        "• /ask <query> - Ask questions (RAG)\n"
        "• /image - Describe an image\n"
        "• /help - Show usage instructions\n\n"
        "Use /help for more details."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command"""
    await update.message.reply_text(
        "📖 *Help*\n\n"
        "Available commands:\n\n"
        "• /start - Start the bot\n"
        "• /ask <query> - Ask a question\n"
        "  Example: /ask What's the company vacation policy?\n"
        "• /image - Upload an image for description\n"
        "• /help - Show this help message\n"
        "• /summarize - Summarize last conversation\n\n"
        "_Powered by RAG + Ollama_",
        parse_mode="Markdown"
    )


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /ask command - Query the RAG system"""
    query = update.message.text.replace("/ask", "").strip()
    user_id = update.effective_user.id
    session = get_user_session(user_id)

    if not query:
        await update.message.reply_text(
            "❓ Please provide a query.\n"
            "Example: /ask What's the vacation policy?"
        )
        return

    # Check cache first
    for cached_query, cached_answer in session["history"]:
        if cached_query.lower() == query.lower():
            await update.message.reply_text(
                f"📋 Here's a cached response (from previous conversation):\n\n{cached_answer}\n\n"
                "_This was retrieved from your conversation history._"
            )
            return

    # Process query with RAG pipeline
    await update.message.reply_text("🔄 Processing your query...")

    try:
        result = rag_pipeline.answer(query)

        answer = result.get("answer", "Sorry, I couldn't generate a response.")
        sources = result.get("sources", [])

        # Format response
        response = f"📝 *Answer:*\n{answer}\n"

        if sources:
            response += "\n📚 *Sources:*\n"
            for i, src in enumerate(sources, 1):
                response += f"  {i}. {src['source']} (score: {src['score']:.2f})\n"

        await update.message.reply_text(response, parse_mode="Markdown")

        # Store in history (keep last 3)
        session["history"].append((query, answer))
        if len(session["history"]) > 3:
            session["history"].pop(0)

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        await update.message.reply_text(
            f"❌ Error processing your query: {str(e)}\n\n"
            "Please try again or check that Ollama is running."
        )


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /image command - Accept image uploads"""
    await update.message.reply_text(
        "🖼️ Please upload an image you'd like me to describe.\n"
        "You can also just send me an image directly."
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle image uploads"""
    user_id = update.effective_user.id
    session = get_user_session(user_id)

    await update.message.reply_text("🔄 Analyzing image...")

    # Get the photo
    photo = update.message.photo[-1]  # Get highest resolution

    # TODO: Implement image description using LLaVA or BLIP
    # For now, placeholder response
    await update.message.reply_text(
        "🖼️ *Image Description*\n\n"
        "⚠️ Image description feature requires additional setup.\n\n"
        "To enable this feature, install:\n"
        "• `pip install transformers torch`\n"
        "• Download a vision model (LLaVA or BLIP)\n\n"
        "This is optional - your RAG system is fully functional!",
        parse_mode="Markdown"
    )

    # Store for summarize feature
    session["last_image"] = {"description": "Image uploaded"}


async def summarize_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /summarize command - Summarize last interaction"""
    user_id = update.effective_user.id
    session = get_user_session(user_id)

    history = session.get("history", [])
    last_image = session.get("last_image")

    if not history and not last_image:
        await update.message.reply_text(
            "📝 No recent interactions to summarize.\n"
            "Use /ask to ask questions or upload an image first."
        )
        return

    # Build summary
    summary = "📋 *Recent Interaction Summary*\n\n"

    if history:
        summary += "*Last Questions:*\n"
        for i, (q, a) in enumerate(history, 1):
            summary += f"  {i}. Q: {q}\n"

    if last_image:
        summary += "\n*Last Image:* Uploaded"

    await update.message.reply_text(summary, parse_mode="Markdown")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle regular text messages"""
    await update.message.reply_text(
        "💬 Use /ask <query> to ask questions or /help for options.\n\n"
        "Example: /ask What's the vacation policy?"
    )


def main():
    """Run the bot"""
    global rag_pipeline

    # Get bot token from environment
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN")

    if not bot_token:
        logger.error("TELEGRAM_BOT_TOKEN not set! Please add it to .env file")
        print("Error: TELEGRAM_BOT_TOKEN not found in .env")
        print("Please create a .env file with TELEGRAM_BOT_TOKEN=your_token")
        return

    # Initialize RAG pipeline
    print("Initializing RAG pipeline...")
    try:
        rag_pipeline = create_rag_pipeline(
            documents_dir="data/documents",
            llm_provider="ollama",
            llm_model="llama3",
            top_k=3
        )
        print("RAG pipeline initialized!")
    except Exception as e:
        print(f"Warning: Could not initialize RAG pipeline: {e}")
        print("The bot will still run but /ask won't work until fixed.")

    # Create application
    application = Application.builder().token(bot_token).build()

    # Add command handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("ask", ask_command))
    application.add_handler(CommandHandler("image", image_command))
    application.add_handler(CommandHandler("summarize", summarize_command))

    # Add photo handler (for image uploads)
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    # Add message handler (last, for regular text)
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Start polling
    logger.info("🤖 Bot starting...")
    print("Bot is ready! Press Ctrl+C to stop.")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()