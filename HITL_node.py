from langgraph.types import interrupt, Command
from state import EvalState
 
 
# ── Human in the Loop Node ────────────────────────────────────────
 
def hitl_node(state: EvalState) -> Command:
    """
    Human in the Loop Node:
    1. Shows evaluation results to human via interrupt
    2. Pauses graph — waits for human decision
    3. Uses Command() to route explicitly:
       - Approved  → routes to final_judge with human_approved = True
       - Rejected  → routes to benchmark with feedback in state
    """
 
    # ── Build readable summary for human ─────────────────────────
    evaluation_results = state.get("evaluation_results", {})
 
    summary_lines = []
    summary_lines.append(f"Task: {state['task']}")
    summary_lines.append(f"Classified As: {state['classified_task']}")
    summary_lines.append("")
    summary_lines.append("Evaluation Scores:")
    summary_lines.append("-" * 40)
 
    for model_key, scores in evaluation_results.items():
        summary_lines.append(f"Model: {model_key}")
        summary_lines.append(f"  Accuracy     : {scores.get('accuracy', 'N/A')} / 10")
        summary_lines.append(f"  Faithfulness : {scores.get('faithfulness', 'N/A')} / 10")
        summary_lines.append(f"  Completeness : {scores.get('completeness', 'N/A')} / 10")
        summary_lines.append(f"  Conciseness  : {scores.get('conciseness', 'N/A')} / 10")
        summary_lines.append(f"  Overall      : {scores.get('overall', 'N/A')} / 10")
        summary_lines.append("")
 
    summary_text = "\n".join(summary_lines)
 
    # ── Interrupt — pause and wait for human input ────────────────
    # Expected response format from Streamlit:
    #   {"approved": True}
    #   {"approved": False, "feedback": "your feedback here"}
 
    human_response = interrupt({
        "message": "Please review the evaluation results and approve or reject.",
        "evaluation_summary": summary_text,
        "evaluation_results": evaluation_results
    })
 
    # ── Process human response ────────────────────────────────────
    approved = human_response.get("approved", False)
    feedback = human_response.get("feedback", "")
 
    if approved:
        # Route directly to Final Judge
        return Command(
            goto="final_judge",
            update={
                **state,
                "human_approved": True,
                "human_feedback": "",
                "error": None
            }
        )
    else:
        # Route back to Benchmark with human feedback
        return Command(
            goto="benchmark",
            update={
                **state,
                "human_approved": False,
                "human_feedback": feedback,
                "retry_count": 0,
                "error": None
            }
        )
 