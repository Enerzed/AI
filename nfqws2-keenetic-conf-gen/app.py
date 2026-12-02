import streamlit as st
from agent import graph

st.set_page_config(page_title="nfqws2 config agent")
st.title("nfqws2-keenetic config generator")

request = st.text_area("Request", "Bypass YouTube on Keenetic, interface ppp0")

if st.button("Generate"):
    if not request.strip():
        st.warning("Request is empty")
        st.stop()

    init_state = {
        "user_request": request,
        "plan": "",
        "full_config": "",
        "critique": {},
        "retry_count": 0,
    }

    result = dict(init_state)

    with st.status("Running agents...", expanded=True) as status:
        for step in graph.stream(init_state, stream_mode="updates"):
            for node_name, update in step.items():
                result.update(update)
                st.markdown(f"### `{node_name}`")

                if "plan" in update:
                    st.code(update["plan"], language="text")
                if "full_config" in update:
                    st.code(update["full_config"], language="bash")
                if "critique" in update:
                    st.json(update["critique"])
                    if update["critique"].get("passed"):
                        st.success("Accepted")
                    else:
                        st.warning(f"Retry {result.get('retry_count', 0)}/{2}")
        status.update(label="Done", state="complete")

    st.subheader("Final config")
    st.code(result["full_config"], language="bash")
    st.download_button(
        "Download nfqws2.conf",
        result["full_config"],
        file_name="nfqws2.conf",
        mime="text/plain",
    )