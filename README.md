# 🏋️ FitBuddy – AI Fitness and Nutrition Coach

**FitBuddy** is an AI-powered fitness and nutrition chatbot built with LangChain's ReAct-style `create_agent`, OpenAI GPT-4o-mini, and LangSmith. It answers general fitness questions, can use a restricted Python calculator for arithmetic, and retains recent conversation context during an active session.

### Health and safety

FitBuddy provides general fitness and nutrition information only. It does not diagnose, treat, or replace advice from a qualified healthcare professional. Users with pain, injuries, symptoms, or medical conditions should consult a clinician before changing their exercise or nutrition routine. For severe or sudden symptoms, seek urgent medical care.

### Privacy

Chat messages are sent to OpenAI to generate responses. When LangSmith tracing is enabled, prompts, responses, and tool activity may also be recorded in LangSmith. Avoid entering sensitive personal or medical information.

---

### 💡 What is this App for?

FitBuddy is designed to solve common personal training challenges by serving as an intelligent, interactive companion for:

1. **🏋️ Customized Workout & Training Guidance**:
   - Get personalized routine recommendations for strength training, cardio, HIIT, yoga, and active recovery tailored to your fitness level.
2. **🥗 Nutrition & Macro Planning Advice**:
   - Receive meal tips, protein/macro allocation guidance, and dietary recommendations aligned with your fitness objectives (weight loss, muscle gain, maintenance).
3. **🔢 Arithmetic for Fitness Estimates**:
   - The agent can invoke a restricted Python **Calculator Tool** for arithmetic used in estimates, macros, and conversions. Results depend on the supplied values; the calculator does not measure actual calorie burn or provide medically precise estimates.
4. **🧠 Short-Term Conversation Context**:
   - FitBuddy can use recent messages and goals during the active session. This context is held in memory and is not durable across process restarts.
5. **📊 Agent Tracing**:
   - **LangSmith** can record agent runs, tool calls, inputs and outputs, latency, and token metrics. Traces show execution activity, not private model reasoning.

---

**Available Interfaces:**
- 🌐 **Streamlit Web App** (`streamlit_app.py`) – Interactive graphical user interface with responsive dark styling and quick prompt buttons.
- 🖥️ **Command-Line Interface** (`Langchain_Fitness_ChatBuddy.py`) – Terminal-based interactive agent loop for developers and command-line execution.

---

## 📚 AI and LangChain Concepts Used

1. **ReAct-Style Agent Loop (`create_agent`)**:
   - LangChain coordinates model and tool calls. The model can choose the calculator, use its result, and then provide a response; the implementation does not expose private model reasoning.
2. **Chat Model Integration (`ChatOpenAI`)**:
   - The app configures GPT-4o-mini, response temperature, credentials, and an optional custom API base URL.
3. **Custom Tool Calling (`Tool`)**:
   - A Python calculator is registered as a tool the agent can choose when arithmetic is needed.
4. **Constrained Python Arithmetic**:
   - The calculator parses expressions with Python's AST and permits only selected arithmetic operators rather than evaluating arbitrary Python code.
5. **System Prompting and Safety Instructions**:
   - The agent prompt defines its fitness-coach role, response style, calculator use, and limits around medical advice.
6. **Short-Term Conversation Context**:
   - The backend keeps a process-local rolling buffer of recent turns, while Streamlit maintains the active UI conversation. This is not durable memory across process restarts.
7. **Tracing and Error Handling**:
   - Optional LangSmith tracing records runs and tool activity when enabled. OpenAI SDK errors are logged and surfaced to the user as a general retry message.

## 🏗️ Architecture at a Glance

```mermaid
flowchart LR
    User --> Streamlit
    User --> CLI
    Streamlit -->|message and chat history| Backend
    CLI -->|message| Backend
    Context[Session context] --> Backend
    Backend[chat_with_fitbuddy] --> Agent[LangChain create_agent]
    Agent <-->|model request and response| Model[ChatOpenAI: GPT-4o-mini]
    Agent -->|when arithmetic is needed| Calculator[Python Calculator Tool]
    Calculator -->|calculation result| Agent
    Agent -->|final response| Backend
    Backend --> Streamlit
    Backend --> CLI
    Agent -. optional tracing .-> LangSmith
```

The model may answer directly or call the calculator and use its result before responding. Session context is held in application memory, not durable storage; LangSmith tracing is optional.

## 🧩 Core Python Functions

The backend functions in `Langchain_Fitness_ChatBuddy.py` work together as follows:

- **Calculator:** `_safe_eval()` evaluates only supported arithmetic AST nodes; `simple_calculator()` validates and parses the expression and is registered as the agent's calculator tool.
- **Session context:** `get_session_memory()` retrieves a session's turn list; `append_memory()` adds a turn and trims old ones; `memory_context()` and `format_conversation_history()` prepare recent context for the agent.
- **Agent setup and response:** `init_fitbuddy()` creates the chat model and tool-calling agent. `chat_with_fitbuddy()` is the shared backend handler that sends a message to the agent, extracts its reply, saves the turn, and handles OpenAI API errors.
- **CLI:** `interactive_chat()` reads terminal input and runs the conversation loop. `chat_with_agent()` is its helper, reusing the agent and forwarding each prompt to `chat_with_fitbuddy()`.

The CLI flow is `interactive_chat()` → `chat_with_agent()` → `chat_with_fitbuddy()`. The Streamlit UI calls `chat_with_fitbuddy()` directly.

---

## 🌟 Features

- 🤖 **ReAct-Style Tool-Calling Agent** – Can invoke a restricted calculator for arithmetic and use its result before replying.
- 🧠 **Short-Term Session Context** – Uses recent conversation history during the active session; it is not persistent storage.
- 🔢 **Arithmetic Calculator Tool** – Evaluates supported arithmetic used in estimates and conversions.
- 📊 **LangSmith Observability** – Tracing of runs, tool activity, latency, and token usage when enabled.

## 🖼️ App Preview

![FitBuddy Streamlit app showing the chat interface and sample prompts](Fitbuddy_Streamlit_Cloud_Screenshot.png)

*Illustrative screenshot of the hosted Streamlit interface; the UI may change as the app is updated.*

---

## 📂 Project Structure

```
FitnessApp/
├── Langchain_Fitness_ChatBuddy.py   # Core backend AI engine (ReAct-style tool-calling agent) & CLI script
├── streamlit_app.py                # Streamlit UI application
├── requirements.txt                 # Python dependencies
├── Fitbuddy_Streamlit_Cloud_Screenshot.png # Hosted app screenshot
├── .gitignore                       # Excludes local secrets and virtual environment
├── .env                             # Optional local-only environment config (never commit)
└── README.md                        # Project Documentation
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
- Python **3.12+**
- OpenAI API key
- LangSmith API key *(optional; for tracing)*

### 2. Virtual Environment Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate environment (macOS / Linux)
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Environment Configuration (`.env`)

Configure your keys in the `.env` file located at the project root:

```env
OPENAI_API_KEY="sk-proj-your-openai-key"
LANGSMITH_TRACING="true"
LANGSMITH_API_KEY="lsv2_pt_your-langsmith-key"
LANGSMITH_PROJECT="fitness-app"
LANGSMITH_ENDPOINT="https://apac.api.smith.langchain.com"
```

---

## 🚀 Running the Application

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run streamlit_app.py
```
*Access the Web UI at http://localhost:8501*

### Option 2: Command-Line (CLI) Chatbot

Use the CLI for quick local testing or to chat from a terminal without opening the Streamlit UI. It uses the same LangChain agent, calculator, and chat handler as the web app. The agent is initialized once for the interactive session; conversation context lasts only for the current process.

```bash
python Langchain_Fitness_ChatBuddy.py
```

Example:

```text
=== FitBuddy AI Fitness Coach (CLI Mode) ===
You: If walking burns 100 calories every 20 minutes, estimate the burn for 60 minutes.
FitBuddy: At the same rate, 100 / 20 * 60 = 300 calories. This is an estimate based on the rate you provided.
You: quit
Goodbye! Stay fit!
```

The CLI requires `OPENAI_API_KEY` from the local `.env` file or environment. Model requests use that key and may incur API charges.

## 🌐 Live Demo

FitBuddy is deployed on Streamlit Community Cloud, so **visitors can use it in a browser without installing the app or supplying their own API key**. Requests use the key configured by the app owner:

**https://fitnessapp-h7klc2mc92mjeifcy7qnf5.streamlit.app/**

Source code: https://github.com/career-sonam-m/FitnessApp

> If the app has been idle, Streamlit may show a "wake up" button. Click it and wait a few seconds.

## ☁️ Deploying on Streamlit Community Cloud

Streamlit Community Cloud deploys this app from a GitHub repository and gives it a public URL that you can share. Visitors can use the app, but requests use **your configured OpenAI API key** and may incur charges on your OpenAI account.

### 1. Push the project to GitHub

Create a GitHub repository and push the project files. Do **not** upload `.env`, `.venv`, or API keys. The repository should include at least:

```text
Langchain_Fitness_ChatBuddy.py
streamlit_app.py
requirements.txt
README.md
```

### 2. Create the Streamlit app

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
2. Select **Create app**, then choose your repository, branch, and `streamlit_app.py` as the main file.
3. In the app's advanced settings, select **Python 3.12**.
4. Before launching, open the app's **Settings → Secrets** and add the TOML below, replacing the example values with your own:

```toml
OPENAI_API_KEY = "your-openai-api-key"
LANGSMITH_TRACING = "true"
LANGSMITH_API_KEY = "your-langsmith-api-key"
LANGSMITH_PROJECT = "fitness-app"
LANGSMITH_ENDPOINT = "https://apac.api.smith.langchain.com"
```

`LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, and `LANGSMITH_ENDPOINT` are optional if you do not need tracing. For a LangSmith workspace outside APAC, use its [regional endpoint](https://docs.langchain.com/langsmith/trace-with-langchain).

5. Save the secrets and deploy. Once the app reports that it is running, open its **App URL** and send a message to verify it.
6. Use **Share** in Streamlit Community Cloud to copy the URL for other people.

The app reads credentials from Streamlit Cloud Secrets (or a local `.env` file when running locally). Never commit your secrets or put them in the source code. Since the app uses your API key for every visitor, monitor usage and disable or restrict the app if you need to control costs.

### Sample questions to try

The Streamlit app includes clickable samples for the calculator, workout and nutrition advice, and multi-turn memory. To test memory, send the **Remember my goals** prompt first, then send **Test follow-up memory** in the same conversation.

You can also try:

- “If rowing burns 120 calories every 15 minutes, calculate my burn for 45 minutes. Then estimate 50 minutes at a 10% lower burn rate and show the arithmetic.”
- “I weigh 165 lb. Convert that to kilograms, estimate a daily protein target at 1.6 grams per kg, then suggest three vegetarian meal ideas to help reach it.”
- “Build a 30-minute beginner dumbbell workout for home. I have sensitive knees, so suggest low-impact moves, modifications, and a warm-up.”

---

## 🔍 Observing Agent Execution in LangSmith

### Setting up LangSmith

1. Sign up at **[smith.langchain.com](https://smith.langchain.com)** (free tier is enough).
2. Go to **Settings → API Keys** and create a key (starts with `lsv2_`). Put it in `LANGSMITH_API_KEY`.
3. Set `LANGSMITH_TRACING="true"` and a project name in `LANGSMITH_PROJECT` (it is created automatically on the first trace).
4. **Region matters:** if your LangSmith URL is `apac.smith.langchain.com` (or `eu.smith.langchain.com`), set `LANGSMITH_ENDPOINT` to `https://apac.api.smith.langchain.com` (or `https://eu.api.smith.langchain.com`). US accounts can omit it. A wrong region causes `403 Forbidden` errors in the logs and no traces appear.
5. Restart the app after editing `.env`, since it is read only at startup.
6. On Streamlit Community Cloud, put the same keys in **Secrets** (see the deployment section above).

### Viewing traces

1. Ensure `LANGSMITH_TRACING="true"` is set in your `.env`.
2. Start the Streamlit app or CLI and ask a tool-requiring prompt:
   > *"If I burn 120 calories in 15 minutes of rowing, how many calories will I burn in 45 minutes?"*
3. Log into **[smith.langchain.com](https://smith.langchain.com)**.
4. Select the **`fitness-app`** project to view the agent trace showing:
   - Agent run steps and model/tool activity
   - Tool call inputs/outputs (`Calculator`)
   - Model latency and token usage metrics
