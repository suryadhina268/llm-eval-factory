from typing import TypedDict,Optional



class EvalState(TypedDict) : 
#user input 
    task : str
    sample_inputs : list[str]
# Agent outputs
    classified_task: str
    benchmark_results: dict      
    evaluation_results: dict     
    final_judge_result: str
# Human in loop
    human_approved: bool
    human_feedback: str
# System
    retry_count: int
    error: Optional[str]
