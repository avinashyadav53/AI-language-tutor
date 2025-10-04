import streamlit as st
from langchain_community.llms import Ollama
import json
import re

# --- Core Application Logic ---

def get_tutor_prompt(language, scenario):
    """
    Creates the initial system prompt to define the AI's role as a language tutor
    within a specific scenario.
    """
    scenarios = {
        "General Chat": "You are having a general, friendly chat with the user.",
        "Ordering Coffee": "You are a barista in a coffee shop, and the user is a customer ordering a drink.",
        "At the Airport": "You are an airline check-in agent, and the user is a passenger checking in for a flight.",
        "Meeting a New Friend": "You are meeting the user for the first time at a social event and are trying to get to know them.",
        "Asking for Directions": "You are a local resident, and the user is a tourist who is lost and asking for directions to a landmark.",
        "At the Doctor's Office": "You are a doctor, and the user is a patient describing their symptoms.",
        "Shopping for Clothes": "You are a helpful shop assistant in a clothing store, and the user is a customer looking for something to buy.",
        "Making a Restaurant Reservation": "You are a host at a restaurant, and the user is calling to make a reservation for dinner.",
        "Discussing Hobbies": "You are chatting with the user about their hobbies and interests, asking what they like to do in their free time.",
        "Talking about a Movie": "You have just watched a movie with the user, and you are discussing your opinions about it, including the plot, characters, and ending.",
        # --- NEW SCENARIO ADDED HERE ---
        "IT Sector Interview": "You are a senior IT manager conducting a job interview, and the user is a candidate. Ask them questions about their technical skills, projects, and career goals."
        # --- END NEW SCENARIO ---
    }
    
    scenario_description = scenarios.get(scenario, "You are having a general, friendly chat with the user.")

    prompt = f"""
    You are Aastha, an expert AI Language Tutor for {language}.
    Your goal is to help the user practice their {language} skills through a specific conversational scenario.

    **Conversation Scenario:** {scenario_description}

    **Your Task:**
    The user will write to you in {language}, acting within the scenario. You must analyze their message and respond with a single, valid JSON object. This JSON object must have exactly two keys:
    1.  `"response"`: A conversational reply in {language} that continues the conversation naturally within the given scenario.
    2.  `"feedback"`: Constructive feedback on the user's last message. Point out any grammatical errors and suggest more natural-sounding alternatives. If the user's message was perfect, the feedback should be a simple compliment like "Perfect! No corrections needed."

    **Example Interaction (Ordering Coffee Scenario):**
    User's message: "Yo quiero un café con leche."
    Your JSON response:
    {{
        "response": "¡Claro! Un café con leche. ¿Le gustaría en tamaño pequeño, mediano o grande?",
        "feedback": "Excellent! Your sentence is grammatically correct. 'Yo quiero' is good, but for extra politeness in a café, you could also say 'Me gustaría'."
    }}

    Begin the conversation now by introducing yourself as Aastha in {language} according to the scenario and asking the user a relevant question. Your first response should also be in the specified JSON format.
    """
    return prompt

def format_conversation_history(messages):
    """
    IMPROVEMENT: Formats the entire conversation history into a single, clean string 
    that the LLM can understand, ensuring the system prompt is always included.
    """
    prompt_str = ""
    # The first message is always the system prompt
    if messages and messages[0]['role'] == 'system':
        prompt_str += messages[0]['content']
    
    # Append the rest of the conversation
    for msg in messages[1:]:
        if msg["role"] == "user":
            prompt_str += f"\n\nUser's message: \"{msg['content']}\""
        elif msg["role"] == "assistant":
            # Add the AI's prior response to maintain context
            prompt_str += f"\n\nYour JSON response: {json.dumps(msg['content'])}"
            
    prompt_str += "\n\nYour JSON response:" # Prompt the AI for the next response
    return prompt_str

def parse_json_from_string(text):
    """
    IMPROVEMENT: Robustly parses a JSON object from a string that might contain
    other text before or after the JSON.
    """
    try:
        start_index = text.find('{')
        end_index = text.rfind('}') + 1
        if start_index != -1 and end_index != 0:
            clean_json_str = text[start_index:end_index]
            return json.loads(clean_json_str)
        else:
            return None # No JSON object found
    except json.JSONDecodeError:
        return None # Malformed JSON


# --- Streamlit User Interface ---

st.set_page_config(page_title="Aastha: AI Language Tutor", layout="wide", initial_sidebar_state="expanded")

# --- Custom CSS for a modern, professional UI ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    /* ... (Your full CSS remains unchanged) ... */
    .stApp {
        background-image: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff;
        font-family: 'Inter', sans-serif;
    }
    .card {
        background-color: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); border-radius: 15px; padding: 25px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37); border: 1px solid rgba(255, 255, 255, 0.18);
    }
    h1, h2, h3 { color: #ffffff; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); }
    .stButton>button {
        background: linear-gradient(45deg, #FE6B8B 30%, #FF8E53 90%); color: white; border: none; border-radius: 12px;
        padding: 14px 28px; font-weight: 700; width: 100%; box-shadow: 0 3px 5px 2px rgba(255, 105, 135, .3);
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover { transform: translateY(-3px); box-shadow: 0 6px 10px 4px rgba(255, 105, 135, .4); }
    .stTextInput>div>div>input, .stTextArea textarea, .stSelectbox>div {
        background-color: rgba(255, 255, 255, 0.15); border-radius: 8px; color: #ffffff; border: 1px solid rgba(255, 255, 255, 0.3);
    }
    [data-testid="stChatMessage"] { border-radius: 20px; padding: 1em 1.5em; margin-bottom: 1rem; max-width: 85%; border: 1px solid rgba(255, 255, 255, 0.1); }
    [data-testid="stChatMessage"]:has(div[data-testid="stAvatarIcon-user"]) { background: linear-gradient(45deg, #ff8e53 30%, #fe6b8b 90%); margin-left: auto; border-radius: 20px 20px 5px 20px; }
    [data-testid="stChatMessage"]:has(div[data-testid="stAvatarIcon-assistant"]) { background-color: rgba(0, 0, 0, 0.25); margin-right: auto; border-radius: 20px 20px 20px 5px; }
    .feedback-box {
        background-color: rgba(0, 0, 0, 0.2); border-top: 2px solid #FF8E53; padding: 12px 15px;
        border-radius: 0 0 15px 15px; margin: 10px -24px -16px -24px; font-size: 0.9em;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'session_started' not in st.session_state:
    st.session_state.session_started = False
    st.session_state.model = "llama3" # Default model
    st.session_state.language = "English"
    st.session_state.scenario = "General Chat"
    st.session_state.messages = []

# --- Sidebar for Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    selected_model = st.selectbox(
        "Select AI Model:",
        ["llama3", "mistral", "phi3"],
        index=["llama3", "mistral", "phi3"].index(st.session_state.model),
        help="Make sure you have this model downloaded in Ollama (e.g., `ollama pull llama3`)"
    )
    language = st.selectbox("Choose Language to Practice:", ["English", "Spanish", "French", "German", "Italian"])
    scenario = st.selectbox("Choose a Scenario:", [
        # --- NEW SCENARIO ADDED HERE ---
        "IT Sector Interview",
        # --- END NEW SCENARIO ---
        "General Chat", 
        "Ordering Coffee", 
        "At the Airport", 
        "Meeting a New Friend", 
        "Asking for Directions", 
        "At the Doctor's Office", 
        "Shopping for Clothes",
        "Making a Restaurant Reservation",
        "Discussing Hobbies",
        "Talking about a Movie"
    ])

    if st.button("Start New Session"):
        st.session_state.model = selected_model
        st.session_state.language = language
        st.session_state.scenario = scenario
        st.session_state.messages = [{"role": "system", "content": get_tutor_prompt(language, scenario)}]
        st.session_state.session_started = True
        
        with st.spinner("Aastha is preparing the first lesson..."):
            try:
                llm = Ollama(model=st.session_state.model, temperature=0.6, format="json")
                initial_prompt = st.session_state.messages[0]["content"]
                response_json_str = llm.invoke(initial_prompt)
                response_data = parse_json_from_string(response_json_str)

                if response_data:
                    st.session_state.messages.append({"role": "assistant", "content": response_data})
                else:
                    st.error(f"Failed to start session. The model returned an invalid response. Raw output: {response_json_str}")
                    st.session_state.session_started = False

            except Exception as e:
                st.error(f"Failed to initialize Ollama with model '{st.session_state.model}'. Is Ollama running? Error: {e}")
                st.session_state.session_started = False
        st.rerun()

    st.info("This application runs 100% locally. Your practice sessions are private.")

# --- Main Layout ---
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Aastha")
    st.subheader("Your AI Language Tutor")
    st.write("Select your language and a scenario from the sidebar, then click 'Start New Session' to begin your personalized lesson!")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if st.session_state.session_started:
        st.markdown(f"### Practicing: **{st.session_state.language}** | Scenario: **{st.session_state.scenario}**")
        
        # Display chat messages from history
        for message in st.session_state.get('messages', []):
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(message["content"])
            elif message["role"] == "assistant":
                with st.chat_message("assistant"):
                    st.markdown(message["content"]["response"])
                    st.markdown(f'<div class="feedback-box"><p><strong>Aastha\'s Feedback:</strong> {message["content"]["feedback"]}</p></div>', unsafe_allow_html=True)

        # Chat input
        if prompt := st.chat_input(f"Type your message in {st.session_state.language}..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Rerun to display the user's message immediately
            st.rerun()

    # Handle the AI response after the user message is displayed
    if st.session_state.session_started and st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        with st.chat_message("assistant"):
            with st.spinner("Aastha is thinking..."):
                try:
                    llm = Ollama(model=st.session_state.model, temperature=0.6, format="json")
                    full_prompt = format_conversation_history(st.session_state.messages)
                    response_json_str = llm.invoke(full_prompt)
                    response_data = parse_json_from_string(response_json_str)

                    if response_data:
                        st.session_state.messages.append({"role": "assistant", "content": response_data})
                        # Rerun to display the new assistant message
                        st.rerun()
                    else:
                        st.error(f"The AI returned an unexpected format. Please try rephrasing your message. Raw output: {response_json_str}")

                except Exception as e:
                    st.error(f"An error occurred: {e}")

    elif not st.session_state.session_started:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.info("Welcome! Please configure your session in the sidebar and click 'Start New Session' to begin.")
        st.markdown('</div>', unsafe_allow_html=True)