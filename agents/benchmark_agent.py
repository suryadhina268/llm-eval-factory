import time
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from state import EvalState
from dotenv import load_dotenv
from models_config import BENCHMARK_MODELS
from const import PROMPT_BUILDER_MODEL
import os
 
load_dotenv()
    
 
# ── Step 1: Build base prompt ─────────────────────────────────────
 
def build_base_prompt(classified_task: str, sample_inputs: list[str]) -> str:
    """
    Uses a lightweight Groq model to build the best system prompt
    for the given task type and sample inputs.
    Agent decides the prompt — no hardcoded templates.
    """
    model = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=PROMPT_BUILDER_MODEL,
        temperature=0
    )
 
    samples_text = "\n".join([f"Sample {i+1}: {s}" for i, s in enumerate(sample_inputs)])
 
    builder_prompt = f"""You are a prompt engineering expert.
 
Your job is to write the best possible system prompt for an LLM to perform the following task.
 
Task Type: {classified_task}
 
Sample Inputs the LLM will receive:
{samples_text}
 
Write ONLY the system prompt. No explanation. No preamble.
The system prompt should clearly instruct the LLM on how to handle this task type.
"""
 
    response = model.invoke([HumanMessage(content=builder_prompt)])
    return response.content.strip()
 
 
# ── Step 2: Get model instance ────────────────────────────────────
 
def get_model_instance(model_key: str):
    """
    Returns LangChain model object for a given model key.
    """
    config = BENCHMARK_MODELS[model_key]
 
    if config["provider"] == "groq":
        return ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=config["model_id"],
            temperature=0
        )
    elif config["provider"] == "google":
        return ChatGoogleGenerativeAI(
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            model=config["model_id"],
            temperature=0
        )
    else:
        raise ValueError(f"Unknown provider: {config['provider']}")
 
 
# ── Step 3: Invoke model with all sample inputs ───────────────────
 
def invoke_model(model_key: str, system_prompt: str, sample_inputs: list[str]) -> dict:
    """
    Invokes a single model with the base prompt + all sample inputs combined.
    Returns response, latency, token_count.
    """
    model = get_model_instance(model_key)
 
    # Combine all sample inputs into one user message
    combined_inputs = "\n\n".join([f"Input {i+1}:\n{s}" for i, s in enumerate(sample_inputs)])
 
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=combined_inputs)
    ]
 
    # Measure latency
    start_time = time.time()
    response = model.invoke(messages)
    end_time = time.time()
 
    latency = round(end_time - start_time, 2)
 
    # Extract token count from response metadata if available
    token_count = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        token_count = response.usage_metadata.get("output_tokens", 0)
    elif hasattr(response, "response_metadata") and response.response_metadata:
        token_count = response.response_metadata.get("token_usage", {}).get("completion_tokens", 0)
 
    return {
        "response": response.content.strip(),
        "latency": latency,
        "token_count": token_count
    }
 
 
# ── Reflection: Validate benchmark results ───────────────────────
 
def reflect_on_results(benchmark_results: dict) -> bool:
    """
    Checks if all models returned valid non-empty responses.
    Returns True if valid, False if retry needed.
    """
    for model_key, result in benchmark_results.items():
        if not result.get("response") or len(result["response"].strip()) < 10:
            return False
    return True
 
 
# ── Main Benchmark Agent Node ─────────────────────────────────────
 
def benchmark_node(state: EvalState) -> EvalState:
    """
    Benchmark Agent:
    1. Reads task, classified_task, sample_inputs, human_feedback from state
    2. Builds base prompt using lightweight Groq model
    3. Loops over all benchmark models
    4. Invokes each model with same prompt + sample inputs
    5. Reflects on results — retries once if any model failed
    6. Writes benchmark_results back to state
    """
    print("\n" + "=" * 70)
    print("Benchmark Agent reporting! Time to test those models...")
    print("=" * 70)

    try:
        # ── Read from state ───────────────────────────────────────
        task            = state["task"]
        classified_task = state["classified_task"]
        sample_inputs   = state["sample_inputs"]
        human_feedback  = state.get("human_feedback", "")
        retry_count     = state.get("retry_count", 0)
 
        # If human gave feedback on re-run, append it to classified task context
        task_context = classified_task
        if human_feedback:
            task_context = f"{classified_task}. Additional context from user: {human_feedback}"
 
        # ── Build base prompt once ────────────────────────────────
        print("First, I'm building the perfect prompt for your task...")
        base_prompt = build_base_prompt(task_context, sample_inputs)
        print(f"Prompt generated! ({len(base_prompt.split())} words)\n")

        # ── Loop over all models ──────────────────────────────────
        benchmark_results = {}
        total_models = len(BENCHMARK_MODELS)

        print(f"Testing {total_models} models (this might take a moment)...")

        for idx, model_key in enumerate(BENCHMARK_MODELS.keys(), 1):
            model_name = BENCHMARK_MODELS[model_key]["display_name"]
            print(f"  [{idx}/{total_models}] Testing {model_name}...")
            result = invoke_model(model_key, base_prompt, sample_inputs)
            print(f"      Done! (Response: {result['token_count']} tokens, Latency: {result['latency']}s)")
            benchmark_results[model_key] = result

        # ── Reflect on results ────────────────────────────────────
        print("\nValidating all responses...")
        is_valid = reflect_on_results(benchmark_results)

        if not is_valid and retry_count < 1:
            # Retry once — rebuild prompt and re-run all models
            print("Some responses look incomplete. Let me retry...")
            retry_count += 1
            base_prompt = build_base_prompt(task_context, sample_inputs)
            benchmark_results = {}

            for idx, model_key in enumerate(BENCHMARK_MODELS.keys(), 1):
                model_name = BENCHMARK_MODELS[model_key]["display_name"]
                print(f"  Retrying [{idx}/{total_models}] {model_name}...")
                result = invoke_model(model_key, base_prompt, sample_inputs)
                print(f"      Done! (Response: {result['token_count']} tokens, Latency: {result['latency']}s)")
                benchmark_results[model_key] = result

        print("All models tested! Moving to evaluation.\n")

        # ── Write back to state ───────────────────────────────────
        return {
            **state,
            "benchmark_results": benchmark_results,
            "retry_count": 0,         # reset for next agent
            "error": None
        }

    except Exception as e:
        print(f"Oops! Benchmarking failed: {str(e)}\n")
        return {
            **state,
            "error": f"Benchmark Agent failed: {str(e)}"
        }
    

    
 





