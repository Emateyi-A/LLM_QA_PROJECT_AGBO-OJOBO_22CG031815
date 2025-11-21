# LLM_QA_CLI.py
import os
import re
import google.generativeai as genai

# Set your Gemini API Key (pull from environment variables)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Choose a model: gemini-1.5-flash or gemini-1.5-pro
MODEL = "models/gemini-2.5-flash"



# Configure API
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def preprocess(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def build_prompt(processed_question: str) -> str:
    return f"""
You are a helpful question-answering assistant.
The user's processed question is: {processed_question}
Answer clearly and accurately.
"""


def call_gemini(prompt: str):
    if not GEMINI_API_KEY:
        return "(ERROR: GEMINI_API_KEY not set.)"

    model = genai.GenerativeModel(MODEL)
    response = model.generate_content(prompt)
    return response.text


def main():
    question = input("Enter your question: ")

    processed = preprocess(question)
    print("\nProcessed Question:\n", processed)

    prompt = build_prompt(processed)
    answer = call_gemini(prompt)

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()
