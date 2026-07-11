import os
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from state import EvalState
from dotenv import load_dotenv
from const import CLASSIFIER_MODEL
 
load_dotenv()
 
VALID_CATEGORIES = [
    "summarization",
    "question_answering",
    "extraction",
    "reasoning",
    "coding",
    "other"
]
 
CLASSIFIER_SYSTEM_PROMPT = """You are a task classification agent.
 
Classify the given task into exactly ONE of these categories:
- summarization      → user wants to summarize text or content
- question_answering → user wants answers to questions from a given context
- extraction         → user wants to extract specific information from text
- reasoning          → user wants logical reasoning or analysis
- coding             → user wants code generation or debugging
- other              → anything that does not fit above
 
Rules:
- Respond with ONLY the category name. Nothing else.
- No explanation. No punctuation. No quotes.
 
Examples:
"summarize customer complaints"          → summarization
"answer questions from a legal doc"      → question_answering
"extract names and dates from contract"  → extraction
"who is Rohit Sharma"                    → summarization
"find the logical flaw in this argument" → reasoning
"write a python function to sort list"   → coding
"""
 
 
def reflect_on_classification(classified_task: str) -> bool:
    return classified_task.strip().lower() in VALID_CATEGORIES
 
 
def run_classification(task: str) -> str:
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=CLASSIFIER_MODEL,
        temperature=0
    )
    messages = [
        SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
        HumanMessage(content=f"Classify this task: {task}")
    ]
    response = llm.invoke(messages)
    return response.content.strip().lower().strip('"').strip("'")
 
 
def classification_node(state: EvalState) -> EvalState:
    """
    Classification Agent:
    1. Reads task from state
    2. Classifies into one of 6 categories
    3. Reflects — validates category is one of the valid options
    4. Retries once if invalid — defaults to 'other' if still invalid
    5. Writes classified_task back to state
    """
    print("\n" + "=" * 70)
    print("Classification Agent here! Let me understand your task...")
    print("=" * 70)

    try:
        task        = state["task"]
        retry_count = state.get("retry_count", 0)

        print(f"Task: \"{task}\"")
        print("Analyzing task type...")

        classified_task = run_classification(task)

        is_valid = reflect_on_classification(classified_task)

        if not is_valid and retry_count < 1:
            print(f"Hmm, '{classified_task}' doesn't look right. Let me try again...")
            retry_count    += 1
            classified_task = run_classification(task)

            if classified_task not in VALID_CATEGORIES:
                classified_task = "other"

        print(f"Got it! This looks like a '{classified_task}' task.")
        print("Classification complete!\n")

        return {
            **state,
            "classified_task": classified_task,
            "retry_count": 0,
            "error": None
        }

    except Exception as e:
        print(f"Oops! Something went wrong: {str(e)}\n")
        return {
            **state,
            "error": f"Classification Agent failed: {str(e)}"
        }
 