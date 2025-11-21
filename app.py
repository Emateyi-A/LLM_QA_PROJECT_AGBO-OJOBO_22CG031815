# app.py
import os
import re
import google.generativeai as genai
from flask import Flask, render_template, request

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "models/gemini-2.5-flash"


if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def preprocess(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def call_gemini(prompt):
    if not GEMINI_API_KEY:
        return "(ERROR: GEMINI_API_KEY not set.)"
    try:
        model = genai.GenerativeModel(MODEL)
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error calling Gemini API: {e}"


@app.route("/", methods=["GET", "POST"])
def index():
    question = ""
    processed = ""
    answer = ""

    if request.method == "POST":
        question = request.form["question"]
        processed = preprocess(question)
        prompt = f"You are a helpful assistant. User question: {processed}"
        answer = call_gemini(prompt)

    return render_template(
        "index.html",
        original=question,
        processed=processed,
        answer=answer
    )


if __name__ == "__main__":
    app.run(debug=True)
