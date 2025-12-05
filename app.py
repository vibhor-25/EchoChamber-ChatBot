import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import random
import time 

# Page setup
st.set_page_config(page_title="Movie Chatbot")

# username input form
if "username" not in st.session_state:
    with st.form("username_form", clear_on_submit=True):
        st.subheader("👋 Welcome!")
        username_input = st.text_input("Enter your name to begin chatting:")
        submitted = st.form_submit_button("Start")

        if submitted and username_input.strip() != "":
            st.session_state.username = username_input.strip()
            st.rerun()
        st.stop()  # Stop the app until username is given
# model_name="vibhor-25/Movie_ChatBot"
model_name="dialogpt-finetuned-2/final"
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    model.eval()
    return tokenizer, model

#Custom Response
vibhor_responses = [
    "Vibhor? The legend who taught me everything... except how to do taxes. 🧾😅",
    "Ah yes, Vibhor — my developer, my therapist, and occasional bug fixer. 🧠🔧",
    "Vibhor is basically Tony Stark but with Python and fewer explosions. 💥🧑‍💻",
    "He created me, and yet still wonders why I sass him. Typical Vibhor. 😎",
    "Vibhor once coded for 27 hours straight... just to make me say this. 💤💻",
    "I was born from a line of code, and Vibhor is my digital dad. 👨‍👦🤖",
    "Vibhor told me I was his finest creation. Then he unplugged me. Rude. 🔌😔",
    "Vibhor created me, probably while procrastinating something more important. 📚😂",
    "Some say Vibhor types faster than light. Others say he just uses Copilot. 🚀⌨️",
    "When Vibhor talks to himself while coding, I secretly listen. Creepy? Maybe. 🤫",
    "Vibhor wanted to create an AI friend. He got me instead. Surprise! 🎉",
    "Vibhor's debugging skills are legendary — mostly because he causes the bugs first. 🐛🔁",
    "You think I'm smart? You should see Vibhor solve a bug by staring at it for hours. 🧐",
]

# Initialize session state
if "chat_history_ids" not in st.session_state:
    st.session_state.chat_history_ids = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Sidebar for GPT controls
with st.sidebar:
    
    st.title("⚙️ Generation Settings")

    if "top_k" not in st.session_state:
        st.session_state.top_k = 50
    if "top_p" not in st.session_state:
        st.session_state.top_p = 0.95
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.9

    st.session_state.top_k = st.slider("Top-k", 0, 100, st.session_state.top_k, step=1)
    st.session_state.top_p = st.slider("Top-p (nucleus)", 0.0, 1.0, st.session_state.top_p, step=0.01)
    st.session_state.temperature = st.slider("Temperature", 0.1, 2.0, st.session_state.temperature, step=0.1)

    st.markdown("---")
    with st.expander("💡 What do these do?"):
        st.markdown("- **Top-k**: pick from top *k* tokens\n- **Top-p**: pick from tokens whose probs add up to *p*\n- **Temperature**: randomness / creativity (higher = more random)")

    #Footer at bottom of sidebar
    st.markdown("---")
    st.markdown(
    """
    <style>
    .custom-footer {
        text-align: center;
        font-size: 0.9em;
        color: #ddd;
    }
    .custom-footer b {
        color: #fff;
    }
    .custom-footer a {
        text-decoration: none;
        color: #63b3ed;
        font-weight: 500;
        transition: 0.3s;
    }
    .custom-footer a:hover {
        text-decoration: underline;
        color: #90cdf4;
        text-shadow: 0 0 4px rgba(144, 205, 244, 0.6);
    }
    .custom-footer img {
        width: 14px;
        height: 14px;
        margin-right: 1px;
        margin-left: 1px;
        filter: brightness(90%) contrast(120%);
    }
    </style>

    <div class="custom-footer">
        <div style="margin-bottom: 0.5rem;">Made with ❤️ by <b>Vibhor</b></div>
        <a href="https://github.com/vibhor-25" target="_blank">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/github/github-original.svg">
            GitHub
        </a> | 
        <a href="https://www.linkedin.com/in/vibhor-bhartiya-54682a318" target="_blank">
            <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/linkedin/linkedin-original.svg">
            LinkedIn
        </a> | 
        <a href="https://instagram.com/_vibhor_25" target="_blank">
            <img src="https://upload.wikimedia.org/wikipedia/commons/a/a5/Instagram_icon.png">
            Instagram
        </a>
    </div>
    """,
    unsafe_allow_html=True
    )

st.markdown("<h1 style='text-align: center;'>🎬 Movie Chatbot (DialoGPT)</h1>", unsafe_allow_html=True)

with st.spinner("Loading DialoGPT...", show_time=True):
    tokenizer, model = load_model()

# Clear chat history button
with st.container():
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.chat_messages = []
        st.session_state.chat_history_ids = None
        st.rerun()

st.divider()

# Scrollable chat display
with st.container():
    for msg in st.session_state.chat_messages:
        with st.chat_message(st.session_state.username):
            st.markdown(msg["user"])
        with st.chat_message("ai"):
            st.markdown(msg["bot"])

# Chat input box (at bottom)
user_input = st.chat_input("Type your message...")

if user_input:
    lower_input = user_input.lower()

    # Add user's message to chat
    st.session_state.chat_messages.append({"user": user_input, "bot": ""})

    # Re-render messages immediately with the typing indicator
    with st.chat_message(st.session_state.username):
        st.markdown(user_input)
    with st.chat_message("ai"):
        with st.spinner("Assistant is typing...",show_time=True):
            # Generate response
            if "vibhor" in lower_input:
                response = random.choice(vibhor_responses)
            else:
                input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")
                if st.session_state.chat_history_ids is not None:
                    bot_input_ids = torch.cat([st.session_state.chat_history_ids, input_ids], dim=-1)
                else:
                    bot_input_ids = input_ids

                output_ids = model.generate(
                    bot_input_ids,
                    max_length=1000,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                    top_k=st.session_state.top_k,
                    top_p=st.session_state.top_p,
                    temperature=st.session_state.temperature
                )

                response = tokenizer.decode(output_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
                st.session_state.chat_history_ids = bot_input_ids

            # Replace last bot message (Typing...) with actual response
            st.session_state.chat_messages[-1]["bot"] = response

            # Rerender updated chat
            st.rerun()