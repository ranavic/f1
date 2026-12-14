"""Load the dashboard styles and keep the car artwork confined to the event header."""

from pathlib import Path

import streamlit as st

from ui.assets import image_data_uri

CSS_FILE_PATH = Path(__file__).with_name("main.css")


def load_stylesheet() -> str:
    return CSS_FILE_PATH.read_text(encoding="utf-8")


def inject_custom_css() -> None:
    hero = image_data_uri("assets/home/new_hero_bg.png")
    image = f"url('{hero}')" if hero else "none"
    st.html(f"<style>:root{{--race-art:{image}}}\n{load_stylesheet()}</style>")
