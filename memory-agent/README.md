# Mnemora: Advanced AI Memory Agent 🧠

Mnemora is a high-performance AI assistant built with **LangGraph** and **Gemini 1.5/2.0**. It is designed to be your digital second brain, remembering your preferences, facts, and emotional state across every session with persistent storage.

## 🚀 Key Features

- **Memory-First Architecture**: Unlike standard agents, Mnemora reflects on your input *before* responding, ensuring it always has the most up-to-date context about you.
- **Persistent Storage**: All memories are saved to a local `memories.json` file. It never forgets, even if you restart the application.
- **Emotional Intelligence**: Tracks your current mood (happy, frustrated, focused, etc.) and adjusts its personality and tone to match your state.
- **Rich Terminal UI**: A premium console experience powered by the `Rich` library, featuring live spinners, color-coded panels, and real-time session statistics.
- **Autonomous Reflection**: Periodically reviews the conversation flow to detect new facts, update old memories, or prune irrelevant data.
- **Web Search**: Integrated with Tavily for real-time information gathering.

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Rohit-Hubs/AI-Agent.git
   cd AI-Agent/memory-agent
   ```

2. **Set up environment variables**:
   Create a `.env` file or export:
   - `GOOGLE_API_KEY`: Your Gemini API key.
   - `TAVILY_API_KEY`: For web search capabilities.

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Agent**:
   ```powershell
   $env:PYTHONPATH="src"; python src/memory_agent/run.py
   ```

## 🧠 System Architecture

Mnemora uses a cyclic state graph to manage its thoughts:

1. **Reflect**: Analyzes the new user message for extractable memories or mood shifts.
2. **Execute Tools**: Performs the actual storage operations (Upsert/Delete) in the persistent store.
3. **Call Model**: Generates the final user-facing response using retrieved memories and current mood context.
4. **Summarize**: Periodically condenses long conversation histories to maintain high performance and lower token usage.

---
*Built with ❤️ for the future of AI Memory.*
