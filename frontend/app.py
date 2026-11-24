
import os
import re
import requests
import streamlit as st


API_URL = os.getenv(
    "MAINTIDOC_API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="MAINTiDOC",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# API COMMUNICATION
# =====================================================

def check_backend():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def ask_maintidoc(question):
    response = requests.post(
        f"{API_URL}/ask",
        json={"question": question},
        timeout=240
    )
    response.raise_for_status()
    return response.json()


# =====================================================
# SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.title("🔧 MAINTiDOC")
    st.caption("Intelligent Industrial Maintenance")

    st.divider()

    st.subheader("System Status")

    health = check_backend()

    if health and health.get("status") == "ready":
        st.success("Backend connected")

        st.metric(
            "Verified Knowledge Records",
            health.get("verified_records", 0)
        )
    else:
        st.error("Backend unavailable")
        st.caption(
            "Start FastAPI on port 8000."
        )

    st.divider()

    st.subheader("Supported Equipment")

    st.write("⚙️ Electric Motors")
    st.write("💧 Industrial Pumps")

    st.divider()

    st.subheader("Available Features")

    st.write("✅ Automatic fault classification")
    st.write("✅ Manufacturer document retrieval")
    st.write("✅ Grounded maintenance answers")
    st.write("✅ Source references")
    st.write("✅ Chat history")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "MAINTiDOC — Academic Prototype"
    )


# =====================================================
# MAIN INTERFACE
# =====================================================

st.title("MAINTiDOC")
st.caption(
    "AI-powered industrial maintenance assistant"
)

st.write(
    "Describe an equipment problem and receive "
    "possible causes, manufacturer remedies, "
    "and supporting documentation."
)

st.warning(
    "MAINTiDOC provides possible causes, not "
    "confirmed diagnoses. Follow manufacturer "
    "safety instructions and consult qualified "
    "personnel before performing maintenance."
)

st.divider()


# =====================================================
# EXAMPLE QUESTIONS
# =====================================================

if not st.session_state.messages:

    st.subheader("Try a maintenance question")

    examples = [
        "Why is my ABB motor overheating?",
        "What causes excessive motor vibration?",
        "Why won't my Grundfos CR pump start?",
        "Why does my pump start and stop repeatedly?"
    ]

    columns = st.columns(2)

    for index, example in enumerate(examples):
        with columns[index % 2]:
            if st.button(
                example,
                key=f"example_{index}",
                use_container_width=True
            ):
                st.session_state.pending_question = example
                st.rerun()

def format_maintenance_answer(answer):
    """
    Convert MAINTiDOC terminal-style output
    into clean Markdown for Streamlit.
    """

    formatted = []

    for raw_line in answer.splitlines():

        line = raw_line.strip()

        if not line:
            formatted.append("")
            continue

        # Remove terminal separators
        if re.fullmatch(r"[=\-]{5,}", line):
            continue

        # Remove repeated terminal title
        if "MAINTiDOC — GROUNDED MAINTENANCE ANSWER" in line:
            continue

        # Format section headings
        if line in {
            "EXPLANATION",
            "POSSIBLE CAUSES AND MANUFACTURER REMEDIES",
            "SAFETY NOTICE",
        }:
            formatted.append(f"\n### {line.title()}\n")
            continue

        # Format question
        if line.startswith("Question:"):
            formatted.append(
                f"**{line}**\n"
            )
            continue

        # Format numbered evidence
        if re.match(r"^\[S\d+\]\s+Cause:", line):
            formatted.append(
                f"\n**{line}**"
            )
            continue

        # Format corrective actions
        if line.startswith("Recommended action:"):
            action = line.removeprefix(
                "Recommended action:"
            ).strip()

            formatted.append(
                f"**Recommended action:** {action}"
            )
            continue

        # Format manufacturer source
        if line.startswith("Source:"):
            formatted.append(f"*{line}*\n")
            continue

        formatted.append(line)

    return "\n".join(
        item for item in formatted if item
    )




# =====================================================
# DISPLAY CHAT HISTORY
# =====================================================

def show_answer(message):

    formatted_answer = format_maintenance_answer(
        message["content"]
    )

    st.markdown(formatted_answer)

    if message.get("status") == "clarification_required":
        st.info(
            "Please describe one supported "
            "maintenance fault."
        )

    if message.get("status") == "insufficient_evidence":
        st.warning(
            "Insufficient verified evidence was found."
        )

    if message.get("equipment_family"):
        st.caption(
            "Equipment: "
            + message["equipment_family"]
            + " | Fault: "
            + str(message.get("fault_category", "unknown"))
        )

    if message.get("knowledge_source"):
        st.caption(
            "Knowledge source: "
            + message["knowledge_source"]
        )

    sources = message.get("sources", [])

    if sources:
        with st.expander(
            f"📚 Manufacturer Sources ({len(sources)})"
        ):
            for source in sources:

                st.markdown(
                    f"**{source.get('citation', '')}** "
                    f"— {source.get('document', 'Unknown')}, "
                    f"PDF page {source.get('page', '?')}"
                )

                if source.get("cause"):
                    st.caption(
                        "Cause: " + str(source["cause"])
                    )

                st.divider()


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])


# =====================================================
# CHAT INPUT
# =====================================================

question = st.chat_input(
    "Describe your maintenance problem..."
)

pending = st.session_state.pop(
    "pending_question", None
)

if not question and pending:
    question = pending


# =====================================================
# PROCESS QUESTION
# =====================================================

if question:

    question = question.strip()

    if not question:
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Analyzing the maintenance problem..."
        ):

            try:
                result = ask_maintidoc(question)

                assistant_message = {
                    "role": "assistant",
                    "content": result.get(
                        "answer",
                        "No answer returned."
                    ),
                    "status": result.get(
                        "status", "unknown"
                    ),
                    "equipment_family": result.get(
                        "equipment_family"
                    ),
                    "fault_category": result.get(
                        "fault_category"
                    ),
                    "knowledge_source": result.get(
                        "knowledge_source"
                    ),
                    "sources": result.get(
                        "sources", []
                    )
                }

                st.session_state.messages.append(
                    assistant_message
                )

                show_answer(assistant_message)

            except requests.Timeout:
                st.error(
                    "The analysis timed out. "
                    "Please try again."
                )

            except requests.RequestException as error:
                st.error(
                    "Unable to reach the MAINTiDOC API. "
                    "Check that FastAPI is running."
                )
                st.caption(str(error))
