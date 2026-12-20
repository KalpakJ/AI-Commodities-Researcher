"""Streamlit chat page for the research agent.

Run with `uv run streamlit run src/gasdesk/dashboard/chat.py` (needs GASDESK_GEMINI_API_KEY,
Postgres up and data loaded). Each question is answered on its own: the agent does not see
earlier questions in the chat.
"""

from __future__ import annotations

import anyio
import streamlit as st

from gasdesk.agent import toolbox
from gasdesk.agent.gemini import GeminiError
from gasdesk.agent.loop import Answer
from gasdesk.cli import gemini_model
from gasdesk.config import Settings
from gasdesk.mcp_server.server import Backends

EXAMPLES = [
    "How full is EU gas storage against the 5-year range?",
    "What did TTF do over the last two weeks?",
    "How much LNG did the EU send out yesterday compared with a week earlier?",
]


def show_answer(answer: Answer) -> None:
    st.markdown(answer.markdown())
    if answer.refused:
        st.warning("The draft answer failed the citation check, so it was withheld.")
    with st.expander("How this was answered"):
        st.markdown("**Plan**")
        for step in answer.plan.steps or []:
            st.markdown(f"- `{step.tool}`: {step.purpose}")
        st.markdown("**Tool calls**")
        for call in answer.tool_calls:
            status = "ok" if call.ok else f"error: {call.error}"
            st.markdown(f"- `{call.name}` `{call.arguments}`: {status}")
        for issue in answer.issues:
            st.caption(f"Citation check: {issue}")


def main() -> None:
    st.set_page_config(page_title="GasDesk: ask", layout="centered")
    st.title("Ask GasDesk")
    st.caption(
        "Answers come only from GasDesk's public datasets (GIE storage and LNG, ENTSOG flows, "
        "Open-Meteo weather, TTF and Henry Hub prices), with a source on every number. "
        "If the data isn't stored, it says so instead of guessing."
    )

    settings = Settings()
    try:
        model = gemini_model(settings)
    except ValueError as exc:
        st.error(f"{exc}. Get a free key at https://aistudio.google.com/apikey.")
        return

    history: list[Answer] = st.session_state.setdefault("answers", [])
    for past in history:
        st.chat_message("user").markdown(past.question)
        with st.chat_message("assistant"):
            show_answer(past)

    if not history:
        st.caption("Try: " + " · ".join(f"*{q}*" for q in EXAMPLES))
    question = st.chat_input("Ask about EU gas storage, LNG, flows, weather or prices")
    if not question:
        return
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        with st.status("Researching...", expanded=False) as status:
            try:
                answer = anyio.run(
                    toolbox.ask, question, model, Backends.from_settings(settings), status.write
                )
            except GeminiError as exc:
                status.update(label="Gemini failed", state="error")
                st.error(str(exc))
                return
            status.update(label="Done", state="complete")
        show_answer(answer)
    history.append(answer)


if __name__ == "__main__":
    main()
