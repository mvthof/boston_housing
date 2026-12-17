import streamlit as st
import logging

from logging import Logger


LOGGER_NAME = "streamlit_logger"
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


@st.cache_resource
def get_logger() -> Logger:
    logger = logging.getLogger(LOGGER_NAME)
    
    logger.setLevel(LOG_LEVEL)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(LOG_LEVEL)

    formatter = logging.Formatter(
        LOG_FORMAT,
        LOG_DATE_FORMAT)

    stream_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)

    logger.propagate = False

    return logger