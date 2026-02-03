

import os
import re
from typing import List
import google.generativeai as genai

# Read API key
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# Load model
model = genai.GenerativeModel("gemini-2.0-flash")


# NLP helpers 

def preprocess_question(question: str) -> List[str]:
    text = question.lower()
    text = re.sub(r"[^\w\s]", "", text)
    tokens = text.split()
    return tokens


def build_prompt(original_question: str, tokens: List[str]) -> str:
    cleaned_question = " ".join(tokens)
    return (
        "You are a helpful question-answering system for a CLI.\n\n"
        f"Original question:\n{original_question}\n\n"
        f"Preprocessed (cleaned + tokenized):\n{cleaned_question}\n\n"
        "Give a clear and direct answer."
    )


def ask_llm(prompt: str) -> str:
    response = model.generate_content(prompt)
    return response.text.strip()


#CLI main loop

def main():
    print("=== Gemini LLM Q&A CLI ===")
    print("Type a question (or 'quit' to exit)\n")

    while True:
        user_q = input("Your question: ").strip()
        if user_q.lower() in {"quit", "exit"}:
            print("Bye!")
            break

        tokens = preprocess_question(user_q)
        prompt = build_prompt(user_q, tokens)

        try:
            answer = ask_llm(prompt)
        except Exception as e:
            print(f"Error: {e}")
            print("Make sure GEMINI_API_KEY is set.\n")
            continue

        print("\n--- Processed Tokens ---")
        print(tokens)
        print("\n--- Answer ---")
        print(answer)
        print("\n------------------------\n")


if __name__ == "__main__":
    main()
