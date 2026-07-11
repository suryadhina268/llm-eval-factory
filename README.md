# LLM Evaluation Pipeline with Human-in-the-Loop

> An intelligent, multi-agent system for **automated LLM benchmarking and evaluation** with human oversight, built using **LangGraph** and powered by **Groq** and **Google Gemini** models.

---

## 🎯 What Does This Project Do?

This system automatically:
1. **Classifies** your task type (QA, summarization, reasoning, etc.)
2. **Benchmarks** multiple LLM models against your samples
3. **Evaluates** each model's performance across 4 key metrics
4. **Pauses for human review** (Human-in-the-Loop)
5. **Declares a winner** with clear explanations

**Perfect for:** Choosing the right LLM for your use case, A/B testing models, building LLM evaluation pipelines.

---

## 🏗️ Architecture: Multi-Agent Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                     User Input (Task + Samples)                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  📋 Classification Agent                                         │
│  → Analyzes task and classifies it into 6 categories            │
│  → Uses: llama-3.1-8b-instant                                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  🧪 Benchmark Agent                                              │
│  → Builds optimal prompt for the task                           │
│  → Tests 3 models: Llama 3.3 70B, Mixtral 8x7B, Gemini Flash   │
│  → Collects: responses, latency, token counts                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  📊 Evaluation Agent                                             │
│  → Scores each model on 4 criteria (0-10 scale):               │
│     • Accuracy: Is the response correct?                        │
│     • Faithfulness: Does it stick to the input?                 │
│     • Completeness: Does it fully answer?                       │
│     • Conciseness: Is it appropriately detailed?                │
│  → Uses: llama-3.3-70b-versatile                                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  👤 HUMAN IN THE LOOP (HITL)                                     │
│  → Pauses execution                                             │
│  → Shows you all scores                                         │
│  → You decide: APPROVE or REJECT (with feedback)                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
              ┌───────────────┴───────────────┐
              │ APPROVED                      │ REJECTED
              ↓                               ↓
┌─────────────────────────────┐   ┌─────────────────────────────┐
│  ⚖️ Final Judge Agent        │   │  🔄 Re-run Benchmark        │
│  → Declares winner          │   │  → Uses your feedback       │
│  → Explains why it won      │   │  → Loops back to HITL       │
│  → Explains why others lost │   └─────────────────────────────┘
└─────────────────────────────┘
              ↓
┌─────────────────────────────────────────────────────────────────┐
│                      🏆 Final Verdict                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 🤖 **Multi-Agent System**
- **5 specialized agents** working together using LangGraph
- Each agent has a specific role with built-in validation and retry logic

### 🔄 **Human-in-the-Loop (HITL)**
- Execution pauses for human review
- Accept good results or reject with feedback
- Feedback is used to re-run benchmarks with improved prompts

### 📊 **Comprehensive Evaluation**
- **4 scoring criteria** (Accuracy, Faithfulness, Completeness, Conciseness)
- Automated validation ensures scores are consistent
- Uses powerful LLM (Llama 3.3 70B) as the judge

### 💾 **State Management with Checkpointing**
- Uses LangGraph's `MemorySaver` for state persistence
- Can pause and resume execution
- Session-based tracking with thread IDs

### 🎯 **Production-Ready**
- Error handling and automatic retries
- Conversational console output for debugging
- Modular, extensible architecture

---

## 🛠️ Technologies Used

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Framework** | LangGraph | Multi-agent orchestration, state management |
| **LLM Provider** | Groq API | Fast inference for Llama models |
| **LLM Provider** | Google Gemini API | Google's latest models |
| **Models** | Llama 3.3 70B, Mixtral 8x7B, Gemini 1.5 Flash | Benchmarking candidates |
| **Environment** | Python 3.9+ | Runtime |
| **State Management** | TypedDict, MemorySaver | Type-safe state, checkpointing |

---

## 📦 Installation

### Prerequisites
- Python 3.9 or higher
- Groq API key ([Get one here](https://console.groq.com))
- Google AI API key ([Get one here](https://makersuite.google.com/app/apikey))

### Step 1: Clone the Repository
```bash
git clone <your-repo-url>
cd Agentic_ai_LLM_evaluation
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install langgraph langchain-groq langchain-google-genai python-dotenv
```

### Step 4: Set Up API Keys
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

---

## 🚀 Usage

### Run the Evaluation Pipeline

```bash
python main.py
```

### Example Session

```
======================================================================
LLM EVALUATION PIPELINE - Interactive Mode
======================================================================

Enter the Session id : session_001

Enter the task description: Answer questions based on the given passage

How many sample inputs do you want to test? 2

--- Sample Input 1 ---
Enter the sample: Passage: The Indian Premier League was founded in 2008 by the BCCI. It is a professional Twenty20 cricket league. Question: When was IPL founded?

--- Sample Input 2 ---
Enter the sample: Passage: Python was created by Guido van Rossum in 1991. Question: Who created Python?

Inputs received!
   Task: Answer questions based on the given passage
   Samples: 2

======================================================================
Starting Evaluation Pipeline...
======================================================================

======================================================================
Classification Agent here! Let me understand your task...
======================================================================
Task: "Answer questions based on the given passage"
Analyzing task type...
Got it! This looks like a 'question_answering' task.
Classification complete!

======================================================================
Benchmark Agent reporting! Time to test those models...
======================================================================
First, I'm building the perfect prompt for your task...
Prompt generated! (127 words)

Testing 3 models (this might take a moment)...
  [1/3] Testing Llama 3.3 70B...
      Done! (Response: 85 tokens, Latency: 2.3s)
  [2/3] Testing Mixtral 8x7B...
      Done! (Response: 72 tokens, Latency: 1.8s)
  [3/3] Testing Gemini 1.5 Flash...
      Done! (Response: 68 tokens, Latency: 1.2s)

Validating all responses...
All models tested! Moving to evaluation.

======================================================================
Evaluation Agent here! Let me score these responses...
======================================================================
Analyzing 3 model responses...
   Checking: Accuracy, Faithfulness, Completeness, Conciseness
Validating scores...
All scores validated!
Evaluation complete!

======================================================================
HUMAN IN THE LOOP - REVIEW REQUIRED
======================================================================
Task: Answer questions based on the given passage
Classified As: question_answering

Evaluation Scores:
----------------------------------------
Model: Llama 3.3 70B
  Accuracy     : 9 / 10
  Faithfulness : 10 / 10
  Completeness : 9 / 10
  Conciseness  : 8 / 10
  Overall      : 9.0 / 10

Model: Mixtral 8x7B
  Accuracy     : 8 / 10
  Faithfulness : 9 / 10
  Completeness : 8 / 10
  Conciseness  : 9 / 10
  Overall      : 8.5 / 10

Model: Gemini 1.5 Flash
  Accuracy     : 10 / 10
  Faithfulness : 10 / 10
  Completeness : 10 / 10
  Conciseness  : 10 / 10
  Overall      : 10.0 / 10

======================================================================

Do you approve these results? (yes/no): yes

Approved! Proceeding to Final Judge...

======================================================================
Final Judge Agent here! Time to crown the winner...
======================================================================
Reviewing all benchmark results and evaluation scores...
Validating judgment format...
Judgment validated!
Final verdict is ready!

======================================================================
FINAL JUDGMENT
======================================================================
WINNER: gemini-flash
WHY IT WON: Gemini 1.5 Flash delivered perfect scores across all criteria while being the fastest. It provided accurate, faithful, complete, and concise answers to both questions with the lowest latency of 1.2 seconds.

WHY OTHERS WERE NOT CHOSEN:
- llama3-70b: While highly accurate and faithful, it was slightly slower (2.3s) and less concise than Gemini Flash despite strong overall performance.
- mixtral: Good balance of speed and quality, but scored lower on accuracy and completeness compared to both competitors, making it the third choice for this specific task.
======================================================================

Evaluation Complete!
```

---

## 📁 Project Structure

```
Agentic_ai_LLM_evaluation/
│
├── main.py                      # Entry point - orchestrates the workflow
├── state.py                     # TypedDict state definition
├── const.py                     # Model configuration constants
├── models_config.py             # Benchmark model definitions
├── HITL_node.py                 # Human-in-the-Loop node
│
├── agents/
│   ├── classification_agent.py  # Classifies task type
│   ├── benchmark_agent.py       # Tests all models
│   ├── evaluation_agent.py      # Scores model outputs
│   └── final_judge_agent.py     # Declares winner
│
├── .env                         # API keys (not committed to git)
├── .gitignore                   # Excludes .env, __pycache__, etc.
└── README.md                    # This file
```

---

## 🎨 Design Decisions

### Why LangGraph?
- **State Management**: Built-in checkpointing for complex workflows
- **Human-in-the-Loop**: Native support for interrupts and resumption
- **Routing Logic**: `Command()` allows dynamic routing based on conditions
- **Observability**: Clear agent boundaries make debugging easier

### Why Multi-Agent Architecture?
- **Separation of Concerns**: Each agent has a single responsibility
- **Reusability**: Agents can be swapped or extended independently
- **Testability**: Each agent can be tested in isolation
- **Scalability**: Easy to add more models or evaluation criteria

### Why Human-in-the-Loop?
- **Quality Control**: Humans can catch edge cases automated systems miss
- **Feedback Loop**: Rejected results improve future prompts
- **Trust**: Critical decisions require human oversight
- **Learning**: The system improves based on human feedback

---

## 🔮 Future Enhancements

- [ ] **Web UI**: Streamlit/Gradio interface for non-technical users
- [ ] **Cost Tracking**: Monitor API costs per evaluation
- [ ] **Database Integration**: Store evaluation history for analysis
- [ ] **Multi-Model Expansion**: Add OpenAI, Anthropic, Cohere models
- [ ] **Custom Metrics**: User-defined evaluation criteria
- [ ] **Batch Processing**: Evaluate multiple tasks simultaneously
- [ ] **Export Reports**: Generate PDF/HTML evaluation reports
- [ ] **A/B Testing Mode**: Statistical significance testing between models

---

## 🧪 Example Use Cases

### 1. **Choosing the Right Model for Production**
Before deploying an LLM-powered feature, test multiple models on real samples to find the best performer.

### 2. **Model Version Comparison**
When a new model version is released, benchmark it against the current production model.

### 3. **Prompt Engineering**
Test how different prompt strategies affect model performance across providers.

### 4. **Cost-Performance Analysis**
Compare cheaper models vs. expensive ones - find the sweet spot for your use case.

### 5. **Quality Assurance**
Regularly evaluate models to detect performance degradation over time.

---

## 🤝 Contributing

This project is open for improvements! Some areas to contribute:
- Add more LLM providers (OpenAI, Anthropic, Cohere)
- Implement additional evaluation metrics
- Create a web interface
- Add unit tests
- Improve error handling

---

## 📄 License

MIT License - feel free to use this in your projects!

---

## 👤 Author

**Surya Kannan**

- GitHub: [@suryakannan](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- **LangGraph** by LangChain - for the amazing multi-agent framework
- **Groq** - for blazing fast inference
- **Google** - for Gemini models
- **Meta & Mistral AI** - for open-source Llama and Mixtral models

---

## 📝 Citation

If you use this project in your research or work, please cite:

```bibtex
@software{llm_evaluation_pipeline,
  author = {Surya Kannan},
  title = {LLM Evaluation Pipeline with Human-in-the-Loop},
  year = {2024},
  url = {https://github.com/yourusername/Agentic_ai_LLM_evaluation}
}
```

---

<div align="center">

**⭐ If you find this project useful, please give it a star! ⭐**

Made with ❤️ for the AI/ML community

</div>
