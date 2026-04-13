import streamlit as st
import torch
import time

from inference import load_model_and_tokenizer, generate_sql

st.set_page_config(page_title="Text-to-SQL SLM", page_icon="🤖", layout="centered")

@st.cache_resource
def init_system():
    return load_model_and_tokenizer()

with st.spinner("Booting up Transformer..."):
    model, tokenizer, device, sos_idx, eos_idx = init_system()

st.title("Custom Text-to-SQL AI")
st.markdown("Built from scratch using PyTorch and the *Attention Is All You Need* architecture.")
st.divider()

st.subheader("1. Database Context")
context = st.text_area(
    "Enter the CREATE TABLE statement:", 
    value="CREATE TABLE employees (id INTEGER, name VARCHAR, salary INTEGER, department VARCHAR)",
    height=100
)

st.subheader("2. English Query")
question = st.text_input(
    "Ask a question in plain English:", 
    value="What is the name of the employee in the Sales department with a salary greater than 50000?"
)

# Generation Button
if st.button("Generate SQL", type="primary", use_container_width=True):
    if context and question:
        start_time = time.time()
        
        with st.spinner("Generating tokens auto-regressively..."):
            # Call your AI!
            sql_output = generate_sql(model, tokenizer, device, sos_idx, eos_idx, question, context)
            
        end_time = time.time()
        
        # Display the output
        st.success("Query Generated Successfully!")
        st.code(sql_output, language="sql")
        st.caption(f"Generation time: {end_time - start_time:.2f} seconds")
    else:
        st.warning("Please provide both context and a question.")