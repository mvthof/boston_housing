import streamlit as st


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

if THEME not in st.session_state:
    st.session_state.theme = LIGHT

def change_theme():
    current_theme = st.session_state.theme
    
    st.session_state.theme = DARK if current_theme == LIGHT else LIGHT
    
    for key, value in THEMES[st.session_state.theme].items():
        st._config.set_option(key, value)
    
    return

for key, value in THEMES[st.session_state.theme].items():
    st._config.set_option(key, value)

st.title("⚙️ Settings")

st.space("xsmall")

st.button("Dark Mode / Light Mode", on_click=change_theme)

st.space("xxsmall")

st.write("Version: 1.4.2")

st.write("Made with Python and Streamlit")