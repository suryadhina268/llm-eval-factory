import os
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from state import EvalState
from dotenv import load_dotenv
from const import JUDGE_MODEL
 
load_dotenv()
 
# ── Judge System Prompt ───────────────────────────────────────────
 
JUDGE_SYSTEM_PROMPT = """You are the Final Judge of an LLM evaluation system.
 
You will receive:
- The user's task description
- Benchmark results (each model's response and latency)
- Evaluation scores for each model (accuracy, faithfulness, completeness, conciseness, overall)
 
Your job:
1. Announce the WINNING model — the best fit for this specific task
2. Explain WHY it won in 2 simple lines a non-technical user can understand
3. Explain WHY each other model was not chosen — one line per model, simple and honest
 
Tone: Simple, clear, user-friendly. No technical jargon.
 
Format your response EXACTLY like this:
 
WINNER: <model name>
WHY IT WON: <2 lines explaining why this model is best for this task>
 
WHY OTHERS WERE NOT CHOSEN:
- <model name>: <one line reason>
- <model name>: <one line reason>
"""
 
 
# ── Reflection: Validate judge output ────────────────────────────
 
def reflect_on_judgment(judgment: str, benchmark_results: dict) -> bool:
    """
    Validates that:
    1. Response contains WINNER section
    2. Response contains WHY IT WON section
    3. All losing models are mentioned
    """
    if "WINNER:" not in judgment:
        return False
    if "WHY IT WON:" not in judgment:
        return False
    if "WHY OTHERS WERE NOT CHOSEN:" not in judgment:
        return False
 
    # Check all models are addressed
    for model_key in benchmark_results.keys():
        winner_line = judgment.split("WHY IT WON:")[0]
        others_section = judgment.split("WHY OTHERS WERE NOT CHOSEN:")[-1]
        # Either model is the winner or mentioned in others section
        if model_key not in winner_line and model_key not in others_section:
            return False
 
    return True
 
 
# ── Core Judge Call ───────────────────────────────────────────────
 
def run_judgment(state: EvalState) -> str:
    """
    Calls the Judge LLM with all results and returns verdict string.
    """
    model = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=JUDGE_MODEL,
        temperature=0
    )
 
    # Build benchmark summary
    benchmark_text = ""
    for model_key, result in state["benchmark_results"].items():
        benchmark_text += f"\nModel: {model_key}\n"
        benchmark_text += f"  Response : {result['response'][:300]}...\n"
        benchmark_text += f"  Latency  : {result['latency']} seconds\n"
        benchmark_text += f"  Tokens   : {result['token_count']}\n"
 
    # Build evaluation scores summary
    scores_text = ""
    for model_key, scores in state["evaluation_results"].items():
        scores_text += f"\nModel: {model_key}\n"
        scores_text += f"  Accuracy     : {scores.get('accuracy')} / 10\n"
        scores_text += f"  Faithfulness : {scores.get('faithfulness')} / 10\n"
        scores_text += f"  Completeness : {scores.get('completeness')} / 10\n"
        scores_text += f"  Conciseness  : {scores.get('conciseness')} / 10\n"
        scores_text += f"  Overall      : {scores.get('overall')} / 10\n"
 
    user_message = f"""Task: {state['task']}
Classified As: {state['classified_task']}
 
Benchmark Results:
{benchmark_text}
 
Evaluation Scores:
{scores_text}
 
Now announce the winner and explain why others were not chosen.
"""
 
    messages = [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]
 
    response = model.invoke(messages)
    return response.content.strip()
 
 
# ── Main Final Judge Node ─────────────────────────────────────────
 
def final_judge_node(state: EvalState) -> EvalState:
    """
    Final Judge Agent:
    1. Reads all benchmark_results and evaluation_results from state
    2. Announces winner with 2-line user-friendly explanation
    3. Explains why each other model was not chosen
    4. Reflects — validates winner and all models addressed
    5. Retries once if output is invalid
    6. Writes final_judge_result to state
    """
    print("\n" + "=" * 70)
    print("Final Judge Agent here! Time to crown the winner...")
    print("=" * 70)

    try:
        retry_count = state.get("retry_count", 0)

        print("Reviewing all benchmark results and evaluation scores...")

        # ── Run judgment ──────────────────────────────────────────
        judgment = run_judgment(state)

        # ── Reflect ───────────────────────────────────────────────
        print("Validating judgment format...")
        is_valid = reflect_on_judgment(judgment, state["benchmark_results"])

        if not is_valid and retry_count < 1:
            print("Judgment format incomplete. Let me try again...")
            retry_count += 1
            judgment = run_judgment(state)

        print("Judgment validated!")
        print("Final verdict is ready!\n")

        return {
            **state,
            "final_judge_result": judgment,
            "retry_count": 0,
            "error": None
        }

    except Exception as e:
        print(f"Final judgment failed: {str(e)}\n")
        return {
            **state,
            "error": f"Final Judge Agent failed: {str(e)}"
        }
 