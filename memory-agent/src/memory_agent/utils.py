"""Utility functions — multi-provider model loading with tool-binding support."""

from langchain_core.language_models import BaseChatModel


def load_chat_model(model: str) -> BaseChatModel:
    """Load a chat model from a fully-specified 'provider/model' string.

    Supported providers:
        - gemini    → Google Gemini (via langchain-google-genai)
        - openai    → OpenAI GPT    (via langchain-openai)
        - anthropic → Claude        (via langchain-anthropic)

    Args:
        model: String in the format 'provider/model-name'.
            Examples:
                'gemini/gemini-2.5-flash'
                'openai/gpt-4o'
                'anthropic/claude-3-5-sonnet-20240620'

    Returns:
        A BaseChatModel instance ready for ainvoke / bind_tools.

    Raises:
        ValueError: If the format is wrong or the provider is unsupported.
    """
    if "/" not in model:
        raise ValueError(
            f"Invalid model format '{model}'. Expected 'provider/model-name'."
        )

    provider, name = model.split("/", maxsplit=1)
    provider = provider.lower().strip()

    # ─── Google Gemini ───────────────────────────────────────────────────
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise ImportError(
                "Install langchain-google-genai: pip install langchain-google-genai"
            ) from e

        # Ensure the name is just the ID, not models/ID
        model_id = name
        if "/" in model_id:
            model_id = model_id.split("/")[-1]
            
        return ChatGoogleGenerativeAI(
            model=model_id,
            temperature=0.7,
            convert_system_message_to_human=False,
        )

    # ─── OpenAI ──────────────────────────────────────────────────────────
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise ImportError(
                "Install langchain-openai: pip install langchain-openai"
            ) from e

        return ChatOpenAI(model=name, temperature=0.7)

    # ─── Anthropic ───────────────────────────────────────────────────────
    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise ImportError(
                "Install langchain-anthropic: pip install langchain-anthropic"
            ) from e

        return ChatAnthropic(model=name, temperature=0.7)

    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Choose from: gemini, openai, anthropic."
    )