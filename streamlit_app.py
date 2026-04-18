import streamlit as st
import requests

API_URL = "http://localhost:8000/ask"

st.set_page_config(page_title="Dev Docs RAG", page_icon="🤖", layout="centered")

st.title("🤖 Dev Docs RAG Assistant")
st.markdown("Ask questions about your developer documentation!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What is your question?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")
        try:
            response = requests.post(API_URL, json={"question": prompt})
            response.raise_for_status()
            data = response.json()
            answer = data.get("answer", "No answer provided.")
            
            # Format citations
            citations = data.get("citations", [])
            citations_text = ""
            if citations:
                citations_text = "\n\n**Sources:**\n"
                # Use a set to avoid duplicate source URLs
                seen_urls = set()
                for c in citations:
                    url = c.get("source_url")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        title = c.get("page_title", "Link")
                        section = c.get("section_title", "")
                        if section:
                            citations_text += f"- [{title} - {section}]({url})\n"
                        else:
                            citations_text += f"- [{title}]({url})\n"
                
            full_response = answer + citations_text
            message_placeholder.markdown(full_response)
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        except requests.exceptions.RequestException as e:
            error_message = f"Error communicating with API: {str(e)}"
            message_placeholder.markdown(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
        except Exception as e:
            error_message = f"An unexpected error occurred: {str(e)}"
            message_placeholder.markdown(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
