"""Qwen3-0.6B helpers: load the model and generate grounded answers."""
from typing import Any
from transformers import AutoTokenizer, AutoModelForCausalLM
import re

MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT = (
    "You answer questions about the vLLM project. Use ONLY the "
    "context provided. If the context does not contain the answer, "
    "say that you could not find it. Be concise. "
    "Answer in one or two full sentences. If the question asks for a command, "
    "give the full command."
)


def load_model() -> tuple[Any, Any]:
    """Load the Qwen3-0.6B tokenizer and model.

    This is slow, so call it once and reuse the result for every
    question.

    Returns:
        A tuple (tokenizer, model).
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    return (tokenizer, model)


def generate_answer(tokenizer: Any, model: Any,
                    question: str, top_chunks: list[str],
                    max_new_tokens: int = 256) -> str:
    """Generate an answer to a question from the retrieved context.

    The context chunks and the question are put in a chat prompt with
    thinking mode disabled. Decoding is greedy, and any leftover
    <think> block is removed from the output.

    Args:
        tokenizer: The Qwen tokenizer returned by load_model.
        model: The Qwen model returned by load_model.
        question: The question to answer.
        top_chunks: Texts of the retrieved sources used as context.
        max_new_tokens: Maximum number of tokens to generate.

    Returns:
        The answer text, stripped of surrounding whitespace.
    """
    context = "\n\n---\n\n".join(top_chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs_len = inputs["input_ids"].shape[1]

    model_result = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False)
    decode = tokenizer.decode(
        model_result[0][inputs_len:], skip_special_tokens=True)
    decode = re.sub(r"<think>.*?</think>", "", decode, flags=re.S)

    return decode.strip()
