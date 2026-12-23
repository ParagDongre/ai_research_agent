"""All configuration comes from the environment (or a local .env file)."""
import logging
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _env(name, default=""):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    groq_api_key: str = _env("GROQ_API_KEY")
    tavily_api_key: str = _env("TAVILY_API_KEY")
    firecrawl_api_key: str = _env("FIRECRAWL_API_KEY")
    model: str = _env("GROQ_MODEL", "openai/gpt-oss-120b")
    data_dir: str = _env("DATA_DIR", "data")
    max_rounds: int = field(default_factory=lambda: int(os.getenv("MAX_RESEARCH_ROUNDS", "2")))
    max_tool_calls: int = field(default_factory=lambda: int(os.getenv("MAX_TOOL_CALLS", "5")))

    def missing_keys(self):
        """Names (never values) of required keys that are not set."""
        required = {"GROQ_API_KEY": self.groq_api_key, "TAVILY_API_KEY": self.tavily_api_key}
        return [name for name, value in required.items() if not value]


settings = Settings()
