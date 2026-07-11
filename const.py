# ── Prompt Builder Model ──────────────────────────────────────────
# Separate lightweight model just for building the base prompt
PROMPT_BUILDER_MODEL = "llama-3.1-8b-instant"

# ── Evaluator Model ───────────────────────────────────────────────
# Using strongest model for judgment — accuracy matters most here
EVALUATOR_MODEL = "llama-3.3-70b-versatile"

# ── Judge Model ───────────────────────────────────────────────────
# Strongest model — this is the most critical decision
JUDGE_MODEL = "llama-3.3-70b-versatile"

# ── Classifier Model ──────────────────────────────────────────────
CLASSIFIER_MODEL = "llama-3.1-8b-instant"


 