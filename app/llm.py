"""Answer-generation models. The pipeline only depends on the small LLM interface."""
from typing import Protocol


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class GeminiLLM:
    """Text generation with the Gemini API (google-genai SDK)."""

    def __init__(self, api_key: str, model: str, temperature: float = 0.2):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._model = model
        self._temperature = temperature

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=self._types.GenerateContentConfig(temperature=self._temperature),
        )
        return (response.text or "").strip()
