from langgraph.graph import START, StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from state import EvalState
from agents.benchmark_agent import *
from agents.classification_agent import *
from agents.evaluation_agent import *
from agents.final_judge_agent import *
from HITL_node import hitl_node
from models_config import BENCHMARK_MODELS


# ── Define the graph structure ────────────────────────────────────────
builder = StateGraph(EvalState)
memory = MemorySaver()

builder.add_node("classification", classification_node)
builder.add_node("benchmark", benchmark_node)
builder.add_node("evaluation", evaluator_node)
builder.add_node("final_judge", final_judge_node)
builder.add_node("HITL", hitl_node)

builder.add_edge(START, "classification")
builder.add_edge("classification", "benchmark")
builder.add_edge("benchmark", "evaluation")
builder.add_edge("evaluation", "HITL")
builder.add_edge("final_judge", END)

graph = builder.compile(
    checkpointer=memory,         
    interrupt_before=["HITL"]
)


# ══════════════════════════════════════════════════════════════════
# Get User Input Interactively
# ══════════════════════════════════════════════════════════════════

print("=" * 70)
print("LLM EVALUATION PIPELINE - Interactive Mode")
print("=" * 70)

#Get Session value
user_session = input("\nEnter the Session id : ")

# Get task from user
task = input("\nEnter the task description: ").strip()

# Get sample inputs
num_samples = int(input("\nHow many sample inputs do you want to test? "))
sample_inputs = []

for i in range(num_samples):
    print(f"\n--- Sample Input {i+1} ---")
    sample = input("Enter the sample: ").strip()
    sample_inputs.append(sample)

print("\nInputs received!")
print(f"   Task: {task}")
print(f"   Samples: {len(sample_inputs)}")


# ══════════════════════════════════════════════════════════════════
# Step 1: Initial invoke - graph will run until HITL interrupt
# ══════════════════════════════════════════════════════════════════

config = {"configurable": {"thread_id": user_session}}

print("\n" + "=" * 70)
print("Starting Evaluation Pipeline...")
print("=" * 70)

initial_state = {
    "task": task,
    "sample_inputs": sample_inputs,
    "classified_task": "",
    "benchmark_results": {},
    "evaluation_results": {},
    "final_judge_result": "",
    "human_approved": False,
    "human_feedback": "",
    "retry_count": 0,
    "error": None
}

result = graph.invoke(initial_state, config)


# ══════════════════════════════════════════════════════════════════
# Step 2: Graph paused at HITL - Display evaluation results
# ══════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("HUMAN IN THE LOOP - REVIEW REQUIRED")
print("=" * 70)

# Display the evaluation results from state
evaluation_results = result.get("evaluation_results", {})
if evaluation_results:
    print(f"Task: {result.get('task', 'N/A')}")
    print(f"Classified As: {result.get('classified_task', 'N/A')}")
    print("")
    print("Evaluation Scores:")
    print("-" * 40)

    for model_key, scores in evaluation_results.items():
        model_name = BENCHMARK_MODELS[model_key]["display_name"]
        print(f"Model: {model_name}")
        print(f"  Accuracy     : {scores.get('accuracy', 'N/A')} / 10")
        print(f"  Faithfulness : {scores.get('faithfulness', 'N/A')} / 10")
        print(f"  Completeness : {scores.get('completeness', 'N/A')} / 10")
        print(f"  Conciseness  : {scores.get('conciseness', 'N/A')} / 10")
        print(f"  Overall      : {scores.get('overall', 'N/A')} / 10")
        print("")
else:
    print("No evaluation results available")

print("=" * 70)


# ══════════════════════════════════════════════════════════════════
# Step 3: Get human decision
# ══════════════════════════════════════════════════════════════════

decision = input("\nDo you approve these results? (yes/no): ").strip().lower()

if decision == "yes":
    print("\nApproved! Proceeding to Final Judge...")
    final_result = graph.invoke(
        Command(resume={"approved": True}),
        config
    )
else:
    feedback = input("\nEnter your feedback for improvement: ").strip()
    print(f"\nRejected! Re-running benchmark with feedback...")
    final_result = graph.invoke(
        Command(resume={
            "approved": False,
            "feedback": feedback
        }),
        config
    )
    
    # If rejected, loop back - we'll hit HITL again
    # Display results again
    print("\n" + "=" * 70)
    print("HUMAN IN THE LOOP - REVIEW REQUIRED (RETRY)")
    print("=" * 70)

    # Display the evaluation results from state
    evaluation_results = final_result.get("evaluation_results", {})
    if evaluation_results:
        print(f"Task: {final_result.get('task', 'N/A')}")
        print(f"Classified As: {final_result.get('classified_task', 'N/A')}")
        print("")
        print("Evaluation Scores:")
        print("-" * 40)

        for model_key, scores in evaluation_results.items():
            model_name = BENCHMARK_MODELS[model_key]["display_name"]
            print(f"Model: {model_name}")
            print(f"  Accuracy     : {scores.get('accuracy', 'N/A')} / 10")
            print(f"  Faithfulness : {scores.get('faithfulness', 'N/A')} / 10")
            print(f"  Completeness : {scores.get('completeness', 'N/A')} / 10")
            print(f"  Conciseness  : {scores.get('conciseness', 'N/A')} / 10")
            print(f"  Overall      : {scores.get('overall', 'N/A')} / 10")
            print("")
    else:
        print("No evaluation results available")

    print("=" * 70)
    
    # Get decision again
    decision = input("\nDo you approve these results now? (yes/no): ").strip().lower()

    if decision == "yes":
        print("\nApproved! Proceeding to Final Judge...")
        final_result = graph.invoke(
            Command(resume={"approved": True}),
            config
        )
    else:
        print("\nStill rejected. Ending evaluation.")
        exit(0)


# ══════════════════════════════════════════════════════════════════
# Step 4: Display final results
# ══════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("FINAL JUDGMENT")
print("=" * 70)
print(final_result.get("final_judge_result", "No judgment available"))
print("=" * 70)
print("\nEvaluation Complete!")







