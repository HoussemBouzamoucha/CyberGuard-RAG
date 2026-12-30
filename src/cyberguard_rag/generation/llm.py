"""
Stage 8: answer generation with an LLM served by the Groq API.

Groq's free tier allows about 100 requests per day per model. When the
configured model hits its limit, the next model in LLM_FALLBACK_MODELS is
tried, so the app keeps working (last_model records which one answered).
"""

from groq import Groq, RateLimitError

from cyberguard_rag.settings import GROQ_API_KEY, LLM_FALLBACK_MODELS, LLM_MODEL


class LLMUnavailableError(RuntimeError):
    """Every configured model is rate-limited."""


class GroqLLM:
    def __init__(
        self,
        model: str = LLM_MODEL,
        api_key: str | None = GROQ_API_KEY,
        fallback_models: list[str] | None = None,
    ):
        if not api_key:
            raise RuntimeError(
                "No Groq API key found. Set GROQ_API_KEY in the .env file at the "
                "project root (see config/settings.example.env)."
            )
        fallbacks = LLM_FALLBACK_MODELS if fallback_models is None else fallback_models
        self.models = [model] + [m for m in fallbacks if m != model]
        self.model = model
        self.last_model = ""
        # Token accounting, for cost/latency comparisons (cumulative per instance).
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        # Groq's client retries 429s itself; we switch model instead of waiting.
        self._client = Groq(api_key=api_key, max_retries=0)

    def _call(self, model: str, messages: list[dict[str, str]]) -> str:
        options = {}
        if model.startswith("openai/gpt-oss"):
            # Reasoning models: keep the hidden reasoning short for fast answers.
            options["reasoning_effort"] = "low"
        response = self._client.chat.completions.create(
            model=model, messages=messages, temperature=0, **options
        )
        self.calls += 1
        if response.usage is not None:
            self.prompt_tokens += response.usage.prompt_tokens or 0
            self.completion_tokens += response.usage.completion_tokens or 0
        return (response.choices[0].message.content or "").strip()

    def complete(self, messages: list[dict[str, str]]) -> str:
        errors = []
        for model in self.models:
            try:
                text = self._call(model, messages)
            except RateLimitError as error:
                errors.append(f"{model}: {error}")
                continue
            self.last_model = model
            return text
        raise LLMUnavailableError(
            "All Groq models are rate-limited, try again later.\n" + "\n".join(errors)
        )
