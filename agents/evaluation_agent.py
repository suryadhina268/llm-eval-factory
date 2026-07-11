from state import EvalState
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from const import EVALUATOR_MODEL
from langchain_core.messages import SystemMessage, HumanMessage
import os
import json

 
load_dotenv()
  
# ── Evaluation Prompt ─────────────────────────────────────────────
 
EVALUATOR_SYSTEM_PROMPT = """You are an expert LLM output evaluator.
 
You will be given:
- The original task description
- Sample inputs that were given to each model
- Each model's response
 
Your job is to score each model on these 4 criteria (score 0-10 each):
- accuracy       : Is the response correct and relevant to the task?
- faithfulness   : Does it stick to the input? No hallucination?
- completeness   : Does it fully address the task?
- conciseness    : Is the response appropriately detailed — not too long, not too short?
 
Return ONLY a valid JSON object in this exact format. No explanation. No preamble:
 
{
  "model_key_1": {
    "accuracy": 8,
    "faithfulness": 7,
    "completeness": 9,
    "conciseness": 8,
    "overall": 8.0
  },
  "model_key_2": {
    "accuracy": 6,
    "faithfulness": 8,
    "completeness": 7,
    "conciseness": 6,
    "overall": 6.75
  }
}
 
Calculate overall as average of the 4 scores.
Use the exact model keys provided to you.
"""
 
 
# ── Reflection: Validate evaluation scores ────────────────────────
 
def reflect_on_scores(evaluation_results: dict, benchmark_results: dict) -> bool:
    """
    Validates that:
    1. All benchmark models have evaluation scores
    2. All scores are between 0-10
    3. Overall score matches average of 4 criteria
    """
    for model_key in benchmark_results.keys():
 
        # Check model exists in evaluation
        if model_key not in evaluation_results:
            return False
 
        scores = evaluation_results[model_key]
        required_keys = ["accuracy", "faithfulness", "completeness", "conciseness", "overall"]
 
        # Check all keys exist
        if not all(k in scores for k in required_keys):
            return False
 
        # Check scores are valid numbers between 0-10
        for key in required_keys:
            val = scores[key]
            if not isinstance(val, (int, float)) or val < 0 or val > 10:
                return False
 
        # Check overall is approximately correct average
        expected_overall = round(
            (scores["accuracy"] + scores["faithfulness"] +
             scores["completeness"] + scores["conciseness"]) / 4, 2
        )
        if abs(scores["overall"] - expected_overall) > 0.5:
            return False
 
    return True
 
 
# ── Core Evaluation Call ──────────────────────────────────────────
 
def run_evaluation(task: str, sample_inputs: list[str], benchmark_results: dict) -> dict:
    """
    Calls the evaluator LLM and returns parsed scores dict.
    """
    model = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=EVALUATOR_MODEL,
        temperature=0        # zero temp for consistent scoring
    )
 
    # Build model responses text for the prompt
    responses_text = ""
    for model_key, result in benchmark_results.items():
        responses_text += f"\nModel: {model_key}\n"
        responses_text += f"Response: {result['response']}\n"
        responses_text += f"Latency: {result['latency']} seconds\n"
        responses_text += "-" * 40
 
    # Build sample inputs text
    samples_text = "\n".join([f"Input {i+1}: {s}" for i, s in enumerate(sample_inputs)])
 
    user_message = f"""Task: {task}
 
Sample Inputs:
{samples_text}
 
Model Responses to Evaluate:
{responses_text}
 
Score each model using the exact model keys shown above.
"""
 
    messages = [
        SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]
 
    response = model.invoke(messages)
    raw_text = response.content.strip()
 
    # Parse JSON response
    # Remove markdown code blocks if model adds them
    clean_text = raw_text.replace("```json", "").replace("```", "").strip()
    scores = json.loads(clean_text)
 
    return scores
 
 
# ── Main Evaluator Agent Node ─────────────────────────────────────
 
def evaluator_node(state: EvalState) -> EvalState:
    """
    Evaluator Agent:
    1. Reads task, sample_inputs, benchmark_results from state
    2. Scores each model on accuracy, faithfulness, completeness, conciseness
    3. Reflects — validates all scores are present, valid, and consistent
    4. Retries once if scores are invalid
    5. Writes evaluation_results back to state
    """
    print("\n" + "=" * 70)
    print("Evaluation Agent here! Let me score these responses...")
    print("=" * 70)

    try:
        # ── Read from state ───────────────────────────────────────
        task              = state["task"]
        sample_inputs     = state["sample_inputs"]
        benchmark_results = state["benchmark_results"]
        retry_count       = state.get("retry_count", 0)

        num_models = len(benchmark_results)
        print(f"Analyzing {num_models} model responses...")
        print("   Checking: Accuracy, Faithfulness, Completeness, Conciseness")

        # ── Run evaluation ────────────────────────────────────────
        evaluation_results = run_evaluation(task, sample_inputs, benchmark_results)

        # ── Reflect on scores ─────────────────────────────────────
        print("Validating scores...")
        is_valid = reflect_on_scores(evaluation_results, benchmark_results)

        if not is_valid and retry_count < 1:
            print("Scores look inconsistent. Let me re-evaluate...")
            retry_count += 1
            evaluation_results = run_evaluation(task, sample_inputs, benchmark_results)

        print("All scores validated!")
        print("Evaluation complete!\n")

        # ── Write back to state ───────────────────────────────────
        return {
            **state,
            "evaluation_results": evaluation_results,
            "retry_count": 0,
            "error": None
        }

    except json.JSONDecodeError as e:
        print(f"Failed to parse evaluation scores: {str(e)}\n")
        return {
            **state,
            "error": f"Evaluator Agent: Failed to parse scores as JSON — {str(e)}"
        }

    except Exception as e:
        print(f"Evaluation failed: {str(e)}\n")
        return {
            **state,
            "error": f"Evaluator Agent: Failed — {str(e)}"
        }
 