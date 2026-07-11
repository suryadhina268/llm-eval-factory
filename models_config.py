# ── Models available for benchmarking ────────────────────────────
# Add or remove models here — benchmark agent loops dynamically
BENCHMARK_MODELS = {
    "llama3-70b": {
        "provider": "groq",
        "model_id": "llama-3.3-70b-versatile",
        "display_name": "Llama 3.3 70B"
    },
    "llama3-8b": {
        "provider": "groq",
        "model_id": "llama-3.1-8b-instant",
        "display_name": "Llama 3.1 8B"
    }
    # "gemini-flash": {
    #     "provider": "google",
    #     "model_id": "gemini-1.5-flash",
    #     "display_name": "Gemini 1.5 Flash"
    # }
}