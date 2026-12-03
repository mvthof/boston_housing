import streamlit as st
import logging


LOGGER_NAME = "streamlit_logger"
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


@st.cache_resource
def get_logger():
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(LOG_LEVEL)

    ch = logging.StreamHandler()
    ch.setLevel(LOG_LEVEL)

    formatter = logging.Formatter(
        LOG_FORMAT,
        LOG_DATE_FORMAT)

    ch.setFormatter(formatter)

    logger.addHandler(ch)

    logger.propagate = False

    return logger