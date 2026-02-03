
"""
Streamlit Web GUI for Gemini LLM Q&A system.
Uses: gemini-2.0-flash
"""

import os
import re
from typing import List

import streamlit as st
import google.generativeai as genai


GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ GEMINI_API_KEY is not set in your environment.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# Load the updated model
model = genai.GenerativeModel("gemini-2.0-flash")

#   NLP HELPER FUNCTIONS

def preprocess_question(question: str) -> List[str]:
    """Lowercase, remove punctuation, tokenize."""
    text = question.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def build_prompt(original: str, tokens: List[str]) -> str:
    """Build a clean prompt for Gemini."""
    cleaned = " ".join(tokens)
    return (
        "You are a helpful question-answering AI assistant.\n\n"
        f"Original question:\n{original}\n\n"
        f"Preprocessed form (lowercase, no punctuation, tokenized):\n{cleaned}\n\n"
        "Provide a clear, direct answer. "
        "If the question is incomplete, ask for clarification."
    )


def ask_gemini(prompt: str) -> str:
    """Send prompt to Gemini API."""
    response = model.generate_content(prompt)
    return (response.text or "").strip()


#   STREAMLIT UI

def main():
    st.set_page_config(page_title="Gemini LLM Q&A", page_icon="💬")
    st.title("💬 Gemini LLM Question & Answer App")

    st.write("Type any natural-language question below.")

    # Input box
    question = st.text_area(
        "Your Question:",
        placeholder="Ask me anything...",
        height=140
    )

    # Button
    if st.button("Ask Gemini"):
        if not question.strip():
            st.error("Please enter a question.")
            return

        try:
            # Preprocess
            tokens = preprocess_question(question)
            processed_text = " ".join(tokens)

            # Build prompt + ask Gemini
            prompt = build_prompt(question, tokens)
            answer = ask_gemini(prompt)

            # Output sections
            st.subheader("🔍 Processed Question")
            st.code(processed_text)

            st.subheader("🧠 Gemini Answer")
            st.write(answer)

        except Exception as e:
            st.error(f"❌ Error calling Gemini API: {e}")


if __name__ == "__main__":
    main()
