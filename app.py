import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="Air Quality Assistant", page_icon="🌍")

st.title("🌍 Air Quality Assistant")
st.write("Ask questions about air quality data")

# input utilisateur
question = st.text_input("Your question:")

if st.button("Ask"):
    if question:
        with st.spinner("Thinking..."):
            response = requests.post(
                API_URL,
                json={"question": question}
            )

            if response.status_code == 200:
                answer = response.json()["answer"]

                st.subheader("Answer")
                st.write(answer)
            else:
                st.error("Error calling API")