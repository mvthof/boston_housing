import os
import time
import streamlit as st
import pandas as pd

from constants import (
    CONTACT_US_DATA_FILE_PATH, 
    MAIN_CONTENT_WIDTH, 
    SOURCE_FOLDER_NAME
)


THEME = "theme"
LIGHT = "light"
DARK = "dark"
WHITE = "white"
BLACK = "black"

THEMES = {
    LIGHT: {
        "theme.base": LIGHT,
        "theme.backgroundColor": WHITE,
        "theme.primaryColor": "#5591f5",
        "theme.textColor": "#0a1464",
    },
    DARK: {
        "theme.base": DARK,
        "theme.backgroundColor": BLACK,
        "theme.primaryColor": "#c98bdb",
        "theme.textColor": WHITE,
    },
}

MESSAGE_MAXIMUM_LENGTH = 300


if THEME not in st.session_state:
    st.session_state.theme = DARK

def change_theme() -> None:
    current_theme = st.session_state.theme
    
    st.session_state.theme = DARK if current_theme == LIGHT else LIGHT
    
    for key, value in THEMES[st.session_state.theme].items():
        st._config.set_option(key=key, value=value)
    
    st.rerun()

    return

st.title("⚙️ Settings")

st.space("xsmall")

st.badge(label="New", icon=None, color="green", width="content")

st.button(label="Light Mode / Dark Mode", on_click=change_theme)

st.space("xxsmall")

st.write("Troubleshooting?")

@st.dialog(title="If you're troubleshooting or have any questions, send us a message", width="medium", dismissible=True)
def contact_us_dialog() -> None:
    st.space("xxsmall")

    with st.form(key="contact_us_form", clear_on_submit=True, border=False, width=MAIN_CONTENT_WIDTH):
        name = st.text_input(label="**Name**", type="default")
        email = st.text_input(label="**Email address**", type="email")
        message = st.text_area(label="**Message**")

        send_message_button = st.form_submit_button(label="Send Message", width="content")

    if send_message_button:
        if "@" not in email:
            st.error("Specify an @ character in your email address.")
            st.stop()
        elif message != "" and len(message) > MESSAGE_MAXIMUM_LENGTH:
            st.error(
                body=f"The message from the form must be specified in less than or equal to {MESSAGE_MAXIMUM_LENGTH} characters.", 
                width=MAIN_CONTENT_WIDTH)
            st.stop()
        else:
            st.success("Thank you for your message!", width=MAIN_CONTENT_WIDTH)

            contact_us_data_full_path = os.path.abspath(CONTACT_US_DATA_FILE_PATH)

            contact_us_data_full_path = contact_us_data_full_path.replace(os.sep + SOURCE_FOLDER_NAME, "")   
    
            contact_us_data_frame = None

            contact_us_data_frame_columns = [
                "Name", "Email", "Message"
            ]

            if os.path.isfile(path=contact_us_data_full_path):
                contact_us_data_frame = pd.read_csv(filepath_or_buffer=contact_us_data_full_path, sep=",", header=0)
            else:
                contact_us_data_frame = pd.DataFrame(data=None, columns=contact_us_data_frame_columns)

                contact_us_data_frame.to_csv(path_or_buf=contact_us_data_full_path, sep=",", index=False)

            contact_us_data_frame_dictionaries = contact_us_data_frame.to_dict("records")

            contact_us_data_new_row = {
                contact_us_data_frame_columns[0]: name, 
                contact_us_data_frame_columns[1]: email, 
                contact_us_data_frame_columns[2]: message
            }
    
            contact_us_data_frame_dictionaries.append(contact_us_data_new_row)
    
            new_contact_us_data_frame = pd.DataFrame(data=contact_us_data_frame_dictionaries)

            new_contact_us_data_frame.to_csv(path_or_buf=contact_us_data_full_path, index=False)

            # Add time sleep and st.rerun() here so the form dialog closes after some time after submitting the form
            time.sleep(1.75)

            st.rerun()

contact_us_button = st.button(
    label="Contact Us", 
    width="content")

if contact_us_button:
    contact_us_dialog()

st.space("xxsmall")

st.write("""
Version: 1.7.1\n
Made with Python and Streamlit.
""")