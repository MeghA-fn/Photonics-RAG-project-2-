import os
import hmac
import threading

import streamlit as st
import requests

# -----------------------------------------------------
# 13.1 Page Configuration
# -----------------------------------------------------
st.set_page_config(
    page_title="Photonics RAG",
    page_icon="🔬",
    layout="wide"
)

# -----------------------------------------------------
# Demo Usage Limit
# -----------------------------------------------------
MAX_DEMO_QUESTIONS = 30


@st.cache_resource
def get_demo_usage():
    return {
        "count": 0,
        "lock": threading.Lock()
    }


# -----------------------------------------------------
# Demo Password Protection
# -----------------------------------------------------
DEMO_PASSWORD = os.getenv("PHOTONICSRAG_DEMO_PASSWORD")

if not DEMO_PASSWORD:
    st.error("Demo password is not configured.")
    st.stop()

if not st.session_state.get("authenticated", False):

    st.title("Photonics RAG - Secure Demo")

    entered_password = st.text_input(
        "Enter demo password:",
        type="password"
    )

    if st.button("Unlock Demo"):

        if hmac.compare_digest(entered_password, DEMO_PASSWORD):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")

    st.stop()


# Shared usage counter across visitor sessions
usage = get_demo_usage()


# -----------------------------------------------------
# Title
# -----------------------------------------------------
st.title("Photonics RAG Assistant")

st.write("Ask questions related to photonics")


# -----------------------------------------------------
# 13.3 Sidebar
# -----------------------------------------------------
st.sidebar.title("About")

st.sidebar.info("""
This AI assistant answers the questions
related to Photonics world
""")


# -----------------------------------------------------
# User Input
# -----------------------------------------------------
question = st.text_input(
    "Ask a Photonics question (maximum 500 characters):",
    max_chars=500
)


# -----------------------------------------------------
# Ask Button
# -----------------------------------------------------
if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:

        # Check shared demo usage limit
        with usage["lock"]:

            limit_reached = (
                usage["count"] >= MAX_DEMO_QUESTIONS
            )

            if not limit_reached:
                usage["count"] += 1

        if limit_reached:

            st.warning(
                "Demo question limit reached. Please try again later."
            )
            st.stop()

        with st.spinner("Searching documents and generating answer..."):

            api_url = os.getenv(
                "API_URL",
                "http://photonicsrag-api:8000"
            )

            try:
                response = requests.post(
                    f"{api_url}/ask",
                    json={
                        "question": question
                    },
                    timeout=(5, 120)
                )

                response.raise_for_status()
                result = response.json()

            except requests.Timeout:
                st.error(
                    "The request took too long. Please try again."
                )

            except requests.ConnectionError:
                st.error(
                    "Unable to connect to the Photonics RAG API."
                )

            except requests.HTTPError as e:

                if (
                    e.response is not None
                    and e.response.status_code == 429
                ):
                    st.error(
                        "Gemini API quota exhausted. Please try again later."
                    )
                else:
                    st.error(
                        "The API encountered an error. Please try again later."
                    )

            except requests.RequestException:
                st.error(
                    "An unexpected network error occurred."
                )

            else:

                # ------------------------------------------------
                # No Answer Case
                # ------------------------------------------------
                if result.get("status") == "no_answer_found":

                    st.error(result["message"])

                    st.subheader("Documents Checked")

                    for source in result["sources"]:

                        pages = ", ".join(
                            str(p) for p in source["pages"]
                        )

                        st.write(
                            f"📄 {source['document']} (Pages: {pages})"
                        )

                # ------------------------------------------------
                # Success Case
                # ------------------------------------------------
                else:

                    # 13.8 Better Answer Box
                    st.subheader("💡 Answer")
                    st.info(result["answer"])

                    # 13.7 Confidence Metric
                    st.subheader("Confidence")

                    confidence = result["confidence"]

                    st.metric(
                        label="Confidence Score",
                        value=f"{confidence:.4f}"
                    )

                    # Source Documents
                    st.subheader("📄 Sources")

                    for source in result["sources"]:

                        pages = ", ".join(
                            str(p) for p in source["pages"]
                        )

                        st.write(
                            f"📄 {source['document']} (Pages: {pages})"
                        )


# -----------------------------------------------------
# 13.11 Footer
# -----------------------------------------------------
st.markdown("---")

st.caption(
    "| Photonics RAG System | "
)