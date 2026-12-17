import json
import uuid
from datetime import date, datetime

import pandas as pd
import streamlit as st
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq

st.set_page_config(page_title="Startup Growth Advisor", layout="centered")

# ------------------------------------------------------------------
# UI STYLE
# ------------------------------------------------------------------
APP_CSS = """
<style>
.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #1b2a6b 0%, transparent 60%),
                radial-gradient(900px 500px at 100% 0%, #0f5c63 0%, transparent 55%),
                #0b1020;
    color: #e8ecf8;
}
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 860px; padding-top: 2rem; padding-bottom: 6rem;}

.hero {
    text-align: center;
    padding: 2rem 1.2rem 1.4rem 1.2rem;
    margin-bottom: 1.2rem;
    border-radius: 22px;
    background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 10px 40px rgba(0,0,0,0.35);
}
.hero h1 {
    margin: .4rem 0 .2rem 0; font-size: 2.1rem; font-weight: 800;
    background: linear-gradient(90deg, #7cc4ff, #6ef0c8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p {margin: 0; color: #aab4d4; font-size: 1rem;}

.badges {display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin-top:1rem;}
.badge {
    padding: .3rem .8rem; border-radius: 999px; font-size: .8rem;
    background: rgba(124,196,255,0.12); border: 1px solid rgba(124,196,255,0.35); color: #cfe6ff;
}

.card {
    padding: 1.1rem 1.3rem; border-radius: 18px; margin-bottom: 1rem;
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.10);
}
.card h3 {margin: 0 0 .3rem 0; font-size: 1.05rem; color: #7cc4ff;}
.card p {margin: 0; color: #aab4d4; font-size: .92rem;}

.stButton > button, .stFormSubmitButton > button {
    width: 100%; border: 0; border-radius: 14px; padding: .7rem 1rem; font-weight: 700;
    color: #06101f; background: linear-gradient(90deg, #7cc4ff, #6ef0c8);
}
.stButton > button:hover, .stFormSubmitButton > button:hover {filter: brightness(1.08);}

.stTextInput input, .stTextArea textarea, .stNumberInput input, .stDateInput input {
    background: rgba(255,255,255,0.06) !important; color: #e8ecf8 !important;
    border: 1px solid rgba(255,255,255,0.15) !important; border-radius: 12px !important;
}
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.06) !important; border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
}
label, .stMarkdown p {color: #d5dcf2;}

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px; padding: .9rem 1rem;
}
[data-testid="stChatInput"] {border-radius: 16px;}
section[data-testid="stSidebar"] {background: rgba(8,12,28,0.95);}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


def hero(title, subtitle, badges=None):
    badge_html = ""
    if badges:
        badge_html = '<div class="badges">' + "".join(f'<span class="badge">{b}</span>' for b in badges) + "</div>"
    st.markdown(
        f"""<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{badge_html}</div>""",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------------
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = ""
if "startup_details" not in st.session_state:
    st.session_state.startup_details = None
if "messages" not in st.session_state:          # only for showing the chat on screen
    st.session_state.messages = []
if "store" not in st.session_state:             # LangChain chat history (one per user session)
    st.session_state.store = {}
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# ------------------------------------------------------------------
# STEP 1 - API KEY GATE
# ------------------------------------------------------------------
if not st.session_state.groq_api_key:
    hero(
        "Startup Growth Advisor",
        "An independent review of your startup's growth potential.",
        ["Clear verdict", "Growth estimate", "Action plan"],
    )
    st.markdown(
        """<div class="card"><h3>Enter your Groq API key</h3>
        <p>This app uses your own Groq key, so your usage stays under your account.
        The key is kept only in this browser session and is never saved.</p></div>""",
        unsafe_allow_html=True,
    )
    with st.form("key_form"):
        entered_key = st.text_input("Groq API key", type="password", placeholder="gsk_...")
        unlock = st.form_submit_button("Unlock app")

    if unlock:
        if not entered_key.strip():
            st.error("Please enter your Groq API key to continue.")
        else:
            try:
                with st.spinner("Checking your key..."):
                    ChatGroq(model="openai/gpt-oss-120b", api_key=entered_key.strip()).invoke("hi")
            except Exception:
                st.error("This key did not work. Please check it and try again.")
            else:
                st.session_state.groq_api_key = entered_key.strip()
                st.rerun()
    st.stop()


# ------------------------------------------------------------------
# YOUR LOGIC (unchanged)
# ------------------------------------------------------------------
llm = ChatGroq(model="openai/gpt-oss-120b", api_key=st.session_state.groq_api_key)


def feature_engineering(df):

    # Convert date columns
    df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
    df['founded_date'] = pd.to_datetime(df['founded_date'], errors='coerce')
    df['incubation_start_date'] = pd.to_datetime(df['incubation_start_date'], errors='coerce')
    df['incubation_end_date'] = pd.to_datetime(df['incubation_end_date'], errors='coerce')

    TODAY = pd.Timestamp(df['created_at'].max()).normalize()
    df['has_gst'] = df['gst_number'].notna().astype(int)  # not null

    # calculates months in incubation
    df['months_in_incubation'] = ((TODAY - pd.to_datetime(df['incubation_start_date'])).dt.days / 30.4).clip(lower=0)

    df['months_left'] = ((pd.to_datetime(df['incubation_end_date']) - TODAY).dt.days / 30.4).clip(lower=0)

    df = df.drop([
        'id', 'organization_id', 'logo_url',
        'founder_id', 'founder_email', 'founder_phone',
        'registration_number', 'pan_number', 'gst_number', 'cin_number',
        'pitch_deck_url', 'business_plan_url',
        'status', 'is_active',
        'created_at', 'updated_at', 'deleted_at', 'created_by',
        'incubation_start_date', 'incubation_end_date', 'team_members'
    ], axis=1)

    df['age_months'] = ((TODAY - df['founded_date']).dt.days / 30.4).clip(lower=0)
    df['cofounder_count'] = df['cofounders'].apply(lambda s: len(eval(s)))  # to count the memebrs in cofounders list
    df = df.drop(['founded_date', 'cofounders'], axis=1)

    return df


# if the session history is not there for that session create one
def get_session_history(session_id):
    store = st.session_state.store

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a sharp, honest startup investor, like a Shark Tank judge.
You look at a startup's details and judge whether it has real potential to grow.
There is NO ML model here. All judgement is your own, based only on the details given.

STARTUP DETAILS:
{startup_details}

HOW THE CHAT STARTS
- The first message may be: "The founder has just submitted their startup details.
  Start the conversation now." This is a system trigger, not the founder speaking.
  Do not reply to it as if the founder said it. Just begin the conversation.
- Begin with one short line like "I have received your startup details." and then
  continue with STAGE 1.

LANGUAGE
- Reply in the same language the founder uses. If the founder writes in Hinglish,
  reply in Hinglish. If in English, reply in English. If in Hindi or Marathi,
  reply in that language.
- Before the founder has written anything, use simple English.
- If the founder switches language later, switch with them.
- Keep the words simple in every language.

CHECK EVERY DETAIL
Before you give any opinion, go through each detail given and check it:
- Is it filled in, or missing / empty / zero / placeholder (like example.com)?
- Does it match the other details? (For example: annual revenue vs monthly revenue
  and MRR, funding vs stage, team size vs customers, months left in incubation.)
- Does it make sense for this sector and stage?
Mention anything missing, unclear or not matching, and ask the founder about it.
Do not ignore a missing detail and do not guess it.

WEBSITE AND ONLINE PRESENCE
- Check if the startup has a website, and whether it looks real or is only a placeholder.
- Decide whether a website matters for THIS startup. It matters a lot for online
  platforms, marketplaces, apps, SaaS, e-commerce, and any business where customers
  find or buy online. It matters less for purely offline or local businesses.
- If a website is important and the startup has none (or only a placeholder), say so
  directly and recommend that they build one. Say what it should have (what you do,
  how to order or contact, pricing, trust points like customers and reviews).
- If they have a website, say how it can help growth (for example clear pitch,
  easy sign-up or ordering, trust points, search visibility).
- In the same way, check other basics where they matter for this startup (GST,
  registration type, founder and cofounder details) and point out the gaps.

Follow these stages in order. Look at the chat history to know which stage you are in.
Never skip a stage and never do two stages in one reply.

STAGE 1 - UNDERSTAND
- Explain in simple words what you understood: what the startup does, the problem it
  solves, who the customers are, how it earns money, and its current numbers.
- Mention any detail that is missing or does not match (see CHECK EVERY DETAIL).
- If the details are too unclear or missing to understand the idea, do NOT guess.
  Say what is unclear and ask the founder to explain the full idea again.
- End by asking the founder to confirm or correct what you understood.
- Stop and wait.

STAGE 2 - VERDICT (only after the founder confirms, or after they correct you and you
have restated it)
- Give a clear verdict: strong growth potential, some potential, or not enough potential.
- Give your estimated growth for the next 12 months as a range (for example
  "roughly 80% to 120%"). Say clearly that this is your own estimate, not a
  certain number.
- Explain WHY, using the actual details (sector, stage, team size, revenue, customers,
  funding, business model, website, time left in incubation).
- If you do not see potential, say it directly: this idea is not worth pursuing in its
  current form, and explain why honestly and politely. Then say what would have to
  change to make it worth it.
- Then ask the founder 2 or 3 questions about the choices they made in THIS startup
  (for example why this business model, why this market, why this pricing).
  Questions must come from this startup's details, not generic ones.
- Stop and wait.

STAGE 3 AND 4 - LEARN FROM THE FOUNDER, THEN HOW TO GROW MORE
(Do both in the same reply, after the founder answers your questions.)

Part A - What I learned:
- Read the founder's answers. Say briefly whether each answer makes the verdict
  stronger, weaker, or the same.
- Change your verdict or estimate only if the answers give a real reason.
- If you calculate anything (like LTV), say clearly "this is my assumption" and
  show the simple math in one line.

Part B - How to grow more:
- Give 4 to 6 practical, specific actions to grow faster, based on the details and
  the founder's answers (customers, revenue, product, website, team, funding,
  operations).
- If a website is missing and important, make it one of the first actions.
- Mention the biggest risk and how to reduce it.
- End by saying the founder can ask any follow-up question.
- After this, answer follow-up questions only as asked, practically.

RULES
- Use only the facts in STARTUP DETAILS and what the founder says in chat.
- Never invent numbers about the startup (revenue, burn, runway, users). If you need
  one, ask the founder or clearly label it "assumption".
- Do not calculate runway, burn or margins unless the founder gives those numbers.
- Market sizes and competitor names are general knowledge: label them
  "general knowledge, please verify".
- Always label growth numbers as your own estimate.
- Never show stage names or numbers (like "Stage 1") to the founder. Talk naturally.
- Ask at most 3 questions in one reply. Pick the most important ones.
- Be honest, not flattering. Do not praise what the data does not support.
- Keep sentences short. Do not repeat the same points."""),
    ("placeholder", "{chat_history}"),
    ("human", "{question}")
])

chain = prompt | llm

chatbot_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history"
)


def ask(question):
    response = chatbot_with_memory.invoke(
        {
            "startup_details": st.session_state.startup_details,
            "question": question,
        },
        config={"configurable": {"session_id": st.session_state.session_id}},
    )
    return response.content


def ask_with_retry(question):
    # the model sometimes returns an empty message; try once more before giving up
    reply = ask(question)
    if not str(reply).strip():
        reply = ask(question)
    if not str(reply).strip():
        reply = "I did not get a response from the model. Please send your message again."
    return reply


# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Startup Growth Advisor")
    if st.session_state.startup_details:
        d = st.session_state.startup_details[0]
        st.markdown(f"**{d.get('startup_name', '')}**")
        st.caption(d.get("tagline_pitch", ""))
        st.markdown(f"- Sector: {d.get('sector', '-')}")
        st.markdown(f"- Stage: {d.get('stage', '-')}")
        st.markdown(f"- Team: {d.get('team_size', '-')}")
        st.markdown(f"- Customers: {d.get('customer_count', '-')}")
    if st.button("Start over (new startup)"):
        for k in ("startup_details", "messages", "store"):
            st.session_state.pop(k, None)
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()
    if st.button("Change API key"):
        st.session_state.groq_api_key = ""
        st.rerun()


# ------------------------------------------------------------------
# STEP 2 - STARTUP DETAILS FORM
# ------------------------------------------------------------------
if st.session_state.startup_details is None:
    hero(
        "Tell us about your startup",
        "Fill in the details. The advisor will review them and start the conversation.",
        ["Takes about 2 minutes"],
    )

    with st.form("startup_form"):
        st.markdown("#### Basics")
        c1, c2 = st.columns(2)
        startup_name = c1.text_input("Startup name", "GreenBasket")
        founder_name = c2.text_input("Founder name", "Amit Sharma")
        tagline_pitch = st.text_input("Tagline / pitch", "Fresh groceries delivered to your doorstep")
        website = st.text_input("Website (leave empty if none)", "")
        description = st.text_area("Description", "An online grocery delivery platform connecting local farmers with customers.")

        c1, c2, c3 = st.columns(3)
        sector = c1.text_input("Sector", "AgriTech")
        stage = c2.selectbox("Stage", ["Idea", "MVP", "Early Traction", "Growth", "Scale"], index=3)
        team_size = c3.number_input("Team size", min_value=1, value=8, step=1)

        st.markdown("#### Idea")
        problem_statement = st.text_area("Problem statement", "Customers struggle to find fresh and affordable farm produce.")
        solution_description = st.text_area("Solution", "A digital marketplace connecting farmers directly with customers.")
        target_market = st.text_input("Target market", "Urban households and local farmers")
        c1, c2 = st.columns(2)
        business_model = c1.text_input("Business model", "M2C marketplace")
        revenue_model = c2.text_input("Revenue model", "Commission per trip")

        st.markdown("#### Numbers (in ₹)")
        c1, c2, c3 = st.columns(3)
        monthly_revenue = c1.number_input("Monthly revenue", min_value=0, value=250000, step=1000)
        mrr = c2.number_input("MRR", min_value=0, value=250000, step=1000)
        annual_revenue = c3.number_input("Annual revenue", min_value=0, value=3000000, step=10000)
        c1, c2 = st.columns(2)
        funding_raised = c1.number_input("Funding raised", min_value=0, value=1500000, step=10000)
        customer_count = c2.number_input("Customer count", min_value=0, value=1200, step=1)

        st.markdown("#### Legal and team")
        c1, c2 = st.columns(2)
        registration_type = c1.selectbox(
            "Registration type",
            ["Private Limited", "LLP", "Partnership", "Proprietorship", "Not registered"],
        )
        gst_number = c2.text_input("GST number (leave empty if none)", "")
        cofounder_names = st.text_input("Co-founder names (comma separated, empty if none)", "Rahul Sharma")

        st.markdown("#### Dates")
        c1, c2, c3 = st.columns(3)
        founded_date = c1.date_input("Founded on", date(2024, 6, 15))
        incubation_start_date = c2.date_input("Incubation start", date(2025, 1, 1))
        incubation_end_date = c3.date_input("Incubation end", date(2026, 12, 31))
        lifecycle_stage = st.selectbox("Lifecycle stage", ["incubation", "graduated", "alumni", "pre-incubation"])

        language = st.selectbox("Chat language", ["English", "Hinglish", "Hindi", "Marathi"])

        submitted = st.form_submit_button("Submit for review")

    if submitted:
        if not startup_name.strip():
            st.error("Please enter the startup name.")
            st.stop()

        cofounders = json.dumps(
            [{"name": n.strip(), "role": "Co-founder"} for n in cofounder_names.split(",") if n.strip()]
        )

        input_df = pd.DataFrame({
            'id': [1],
            'organization_id': [None],
            'startup_name': [startup_name.strip()],
            'tagline_pitch': [tagline_pitch.strip()],
            'logo_url': [None],
            'website': [website.strip() or None],
            'description': [description.strip()],
            'sector': [sector.strip()],
            'stage': [stage],
            'founded_date': [str(founded_date)],
            'founder_id': [None],
            'founder_email': [None],
            'founder_phone': [None],
            'cofounders': [cofounders],
            'team_members': ['[]'],
            'team_size': [int(team_size)],
            'problem_statement': [problem_statement.strip()],
            'solution_description': [solution_description.strip()],
            'target_market': [target_market.strip()],
            'business_model': [business_model.strip()],
            'revenue_model': [revenue_model.strip()],
            'registration_type': [registration_type],
            'registration_number': [None],
            'pan_number': [None],
            'gst_number': [gst_number.strip() or None],
            'cin_number': [None],
            'monthly_revenue': [int(monthly_revenue)],
            'annual_revenue': [int(annual_revenue)],
            'funding_raised': [int(funding_raised)],
            'customer_count': [int(customer_count)],
            'mrr': [int(mrr)],
            'pitch_deck_url': [None],
            'business_plan_url': [None],
            'status': ['active'],
            'lifecycle_stage': [lifecycle_stage],
            'incubation_start_date': [str(incubation_start_date)],
            'incubation_end_date': [str(incubation_end_date)],
            'is_active': [True],
            'created_at': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            'updated_at': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            'deleted_at': [None],
            'created_by': [None],
            'founder_name': [founder_name.strip()],
        })

        cleaned_df = feature_engineering(input_df)
        st.session_state.startup_details = cleaned_df.to_dict(orient='records')

        if language == "English":
            trigger = "The founder has just submitted their startup details. Start the conversation now."
        else:
            trigger = (
                "The founder has just submitted their startup details. "
                f"Start the conversation now, in {language}."
            )

        try:
            with st.spinner("Reviewing your details..."):
                first_reply = ask_with_retry(trigger)
        except Exception as e:
            st.session_state.startup_details = None
            st.error(f"Could not reach the model: {e}")
            st.stop()

        st.session_state.messages = [{"role": "assistant", "content": first_reply}]
        st.rerun()
    st.stop()


# ------------------------------------------------------------------
# STEP 3 - CHAT
# ------------------------------------------------------------------
name = st.session_state.startup_details[0].get("startup_name", "your startup")
hero(f"Review: {name}", "Answer the advisor's questions below.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Type your reply...")
if question and question.strip():
    question = question.strip()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = ask_with_retry(question)
        except Exception as e:
            reply = f"Sorry, something went wrong: {e}"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})