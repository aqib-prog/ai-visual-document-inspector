import streamlit as st
from PIL import Image
import pytesseract
import cv2
import numpy as np
import requests


st.set_page_config(page_title="AI Visual Document Inspector")
st.title("AI Visual Document Inspector")


def analyze_with_ollama(text):
    url = "http://localhost:11434/api/generate"
    prompt = f"""
    Analyze this OCR extracted document text:
    Return:
    1. Document Type
    2. Key Details
    3. Summary
    4. Recommendation

    Text:
    {text}
    """
    response = requests.post(url, json={
        "model": "llama3.1:latest",
        "prompt": prompt,
        "stream": False
    })
    return response.json()["response"]


uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")
    text = pytesseract.image_to_string(image)
    st.subheader("Extracted Text")
    st.write(text)

    if st.button("Analyze with AI"):
        with st.spinner("Analyzing..."):
            ai_results = analyze_with_ollama(text)

        st.subheader("AI Analysis Results")
        st.write(ai_results)
