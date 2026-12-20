import os
import re

from groq import Groq  # course: Groq instead of Anthropic (was: from anthropic import Anthropic)

client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=8)  # course: was Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def llm_call(prompt: str, system_prompt: str = "", model="openai/gpt-oss-20b") -> str:  # course: default model was "claude-sonnet-5-5"
    """
    Calls the model with the given prompt and returns the response.

    Args:
        prompt (str): The user prompt to send to the model.
        system_prompt (str, optional): The system prompt to send to the model. Defaults to "".
        model (str, optional): The model to use for the call. Defaults to "claude-sonnet-5-5".

    Returns:
        str: The response from the language model.
    """
    # course: the body is rewritten for Groq's chat API; the Anthropic version called client.messages.create(model, max_tokens=4096, system=system_prompt, messages)
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=8)
    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    response = client.chat.completions.create(
        model=model,
        max_tokens=4096,
        messages=messages,
    )
    return response.choices[0].message.content or ""


def extract_xml(text: str, tag: str) -> str:
    """
    Extracts the content of the specified XML tag from the given text. Used for parsing structured responses

    Args:
        text (str): The text containing the XML.
        tag (str): The XML tag to extract content from.

    Returns:
        str: The content of the specified XML tag, or an empty string if the tag is not found.
    """
    match = re.search(f"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1) if match else ""
