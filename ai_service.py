"""
ai_service.py
-------------
Optional Google Gemini Generative AI integration using safe REST API requests.

SECURITY RULES:
- Never hardcode API keys in source code.
- Send the key via the 'x-goog-api-key' HTTP header (not inside the URL query string).
- Always handle errors gracefully and explain clearly to beginners how to fix them.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Free-tier-friendly Gemini models shown in the sidebar selector
AVAILABLE_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

DEFAULT_GEMINI_MODEL = AVAILABLE_GEMINI_MODELS[0]


def get_configured_api_key(sidebar_key: str = "") -> str:
    """
    Resolve the Gemini API key safely in priority order:
    1. Temporary key typed by the user in the Streamlit sidebar (session only)
    2. GEMINI_API_KEY environment variable (loaded from .env if present)
    3. Never falls back to any hardcoded secret.
    """
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()
    return os.getenv("GEMINI_API_KEY", "").strip()


def _format_context_snippets(context_rows: Optional[List[Dict[str, object]]]) -> str:
    """Format top matching CSV rows as grounding context (lightweight RAG)."""
    if not context_rows:
        return "No directly matching reference notes were found in the local dataset."

    blocks: List[str] = []
    for row in context_rows[:3]:
        blocks.append(
            f"Subject: {row.get('subject', '')}\n"
            f"Topic: {row.get('topic', '')}\n"
            f"Answer: {row.get('answer', '')}\n"
            f"Example: {row.get('example', '')}"
        )
    return "\n\n---\n\n".join(blocks)


def call_gemini(
    prompt: str,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
    system_instruction: str = "",
    temperature: float = 0.5,
    timeout: int = 30,
) -> Tuple[bool, str]:
    """
    Send a prompt to Google Gemini REST API using the official generateContent endpoint.

    Returns:
        (success, text_or_friendly_error_message)
    """
    if not api_key:
        return (
            False,
            "No Gemini API key is configured. Add one in the sidebar or your .env file "
            "to enable live Generative AI mode.",
        )

    url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    payload: Dict[str, object] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.exceptions.Timeout:
        return (
            False,
            "The Gemini API request timed out. Check your internet connection and try again.",
        )
    except requests.exceptions.ConnectionError:
        return (
            False,
            "Could not reach the Gemini API server. Please check your internet connection.",
        )
    except requests.exceptions.RequestException as exc:
        return False, f"Network error while contacting Gemini API: {exc}"

    if response.status_code == 200:
        try:
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return False, "Gemini returned an empty response. Please try rephrasing your question."
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                return False, "Gemini did not return any text content."
            return True, text
        except (ValueError, KeyError, IndexError):
            return False, "Could not parse the response received from Gemini API."

    # Clear, beginner-friendly HTTP error messages
    if response.status_code in (401, 403):
        return (
            False,
            "Invalid or unauthorized Gemini API key. Double-check your key from Google AI Studio.",
        )
    if response.status_code == 404:
        return (
            False,
            f"The selected Gemini model ('{model_name}') was not found. "
            "Try selecting another model in the sidebar.",
        )
    if response.status_code == 429:
        return (
            False,
            "Gemini API rate limit or free-tier quota reached. Wait a moment and try again, "
            "or switch to Offline Smart Search mode.",
        )
    return (
        False,
        f"Gemini API returned HTTP {response.status_code}. Please verify your API key and model name.",
    )


def chat_with_gemini(
    question: str,
    chat_history: List[Dict[str, str]],
    context_rows: List[Dict[str, object]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
    simple_english: bool = True,
) -> Tuple[bool, str]:
    """Generate a conversational educational reply grounded in local dataset snippets."""
    style_rule = (
        "Use very simple, clear English suitable for an IT Diploma beginner. "
        "Include a short real-life example when helpful."
        if simple_english
        else "Use clear academic English suitable for college exam preparation."
    )
    system_instruction = (
        "You are a friendly, patient AI Study Assistant and IT tutor for college diploma students. "
        f"{style_rule} Format answers cleanly with short paragraphs and bullet points. "
        "If reference notes from the college dataset are provided and relevant, use them to keep "
        "your explanation accurate and syllabus-aligned."
    )

    recent_turns = chat_history[-6:] if chat_history else []
    history_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content'][:500]}" for msg in recent_turns
    )
    context_text = _format_context_snippets(context_rows)

    prompt = (
        f"Reference Notes from Local Dataset:\n{context_text}\n\n"
        f"Recent Conversation:\n{history_text or '(New conversation)'}\n\n"
        f"Student Question: {question}\n\n"
        "Please provide a helpful, accurate educational answer."
    )
    return call_gemini(prompt, api_key=api_key, model_name=model_name, system_instruction=system_instruction)


def explain_topic_with_gemini(
    topic: str,
    level: str,
    context_rows: List[Dict[str, object]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> Tuple[bool, str]:
    """Generate a structured beginner-friendly explanation of any educational topic."""
    system_instruction = (
        "You are an encouraging college tutor. Explain concepts clearly using Markdown headings: "
        "### Simple Explanation, ### Real-Life Example, ### Key Points for Exams, and ### Quick Summary."
    )
    context_text = _format_context_snippets(context_rows)
    prompt = (
        f"Topic: {topic}\n"
        f"Target Level: {level}\n\n"
        f"Optional Reference Notes:\n{context_text}\n\n"
        "Explain this topic clearly so a student can understand it easily and remember it for exams."
    )
    return call_gemini(prompt, api_key=api_key, model_name=model_name, system_instruction=system_instruction)


def generate_notes_with_gemini(
    topic: str,
    note_length: str,
    context_rows: List[Dict[str, object]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> Tuple[bool, str]:
    """Generate short revision notes or detailed exam notes in clean Markdown."""
    if note_length == "Short Revision Notes":
        format_guide = (
            "Write concise last-minute revision notes (about 150-220 words) using clear headings "
            "and short bullet points: Definition, Core Points, and 1 Quick Example."
        )
    else:
        format_guide = (
            "Write detailed exam-preparation notes with Markdown headings: "
            "1. Definition & Overview, 2. How It Works / Core Concepts, 3. Practical Example, "
            "4. Advantages / Applications, 5. Important Exam Questions & Tips, 6. Quick Summary."
        )

    system_instruction = (
        "You are an expert academic notes writer creating neat, well-structured exam study notes "
        "in Markdown for IT Diploma students."
    )
    context_text = _format_context_snippets(context_rows)
    prompt = (
        f"Topic / Subject: {topic}\n"
        f"Format Requirement: {format_guide}\n\n"
        f"Reference Notes (use if relevant):\n{context_text}"
    )
    return call_gemini(prompt, api_key=api_key, model_name=model_name, system_instruction=system_instruction)


def generate_quiz_with_gemini(
    topic_or_subject: str,
    num_questions: int,
    difficulty: str,
    context_rows: List[Dict[str, object]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> Tuple[bool, List[Dict[str, object]], str]:
    """
    Generate multiple-choice questions (4 options each) in JSON format via Gemini.

    Returns:
        (success, quiz_items, error_message)
    """
    system_instruction = (
        "You are a quiz maker for IT Diploma students. Return ONLY valid JSON (no extra commentary) "
        "matching this exact schema: "
        '[{"question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, '
        '"correct_option": "A", "explanation": "...", "topic": "..."}]'
    )
    context_text = _format_context_snippets(context_rows)
    prompt = (
        f"Create {num_questions} multiple-choice questions on '{topic_or_subject}' "
        f"at the '{difficulty}' difficulty level.\n"
        "Each question must have exactly 4 distinct options labeled A, B, C, and D, "
        "one correct answer letter, and a clear 1-2 sentence explanation.\n\n"
        f"Optional Reference Notes:\n{context_text}"
    )

    ok, raw_text = call_gemini(
        prompt,
        api_key=api_key,
        model_name=model_name,
        system_instruction=system_instruction,
        temperature=0.4,
    )
    if not ok:
        return False, [], raw_text

    # Strip optional markdown code fences (```json ... ```)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return False, [], "Gemini returned quiz text that could not be parsed as valid JSON. Please try again."

    if not isinstance(parsed, list) or not parsed:
        return False, [], "Gemini did not return a valid list of quiz questions."

    quiz_items: List[Dict[str, object]] = []
    for i, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            continue
        options = item.get("options", {})
        correct = str(item.get("correct_option", "")).strip().upper()
        if not all(k in options for k in ("A", "B", "C", "D")) or correct not in ("A", "B", "C", "D"):
            continue
        quiz_items.append(
            {
                "id": i,
                "subject": topic_or_subject,
                "topic": str(item.get("topic", topic_or_subject)),
                "difficulty": difficulty,
                "question": str(item.get("question", "")).strip(),
                "options": {k: str(options[k]).strip() for k in ("A", "B", "C", "D")},
                "correct_option": correct,
                "explanation": str(item.get("explanation", "")).strip(),
                "source": f"Gemini AI ({model_name})",
            }
        )

    if not quiz_items:
        return False, [], "No complete 4-option questions could be extracted from Gemini's output."

    return True, quiz_items, ""
