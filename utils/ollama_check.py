from dataclasses import dataclass, field

import httpx

from config import settings


@dataclass
class OllamaStatus:
    server_running: bool = False
    models_available: dict[str, bool] = field(default_factory=dict)
    error: str | None = None

    @property
    def all_ready(self) -> bool:
        return self.server_running and all(self.models_available.values())


def check_ollama() -> OllamaStatus:
    """Check if Ollama server is running and required models are pulled."""
    status = OllamaStatus()
    required_models = [settings.llm_model, settings.embedding_model]

    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        status.server_running = True

        pulled = {m["name"].split(":")[0] for m in resp.json().get("models", [])}
        for model in required_models:
            status.models_available[model] = model in pulled

    except httpx.ConnectError:
        status.error = (
            "Ollama is not running. Start it with: ollama serve"
        )
        for model in required_models:
            status.models_available[model] = False
    except Exception as e:
        status.error = f"Unexpected error: {e}"
        for model in required_models:
            status.models_available[model] = False

    return status
