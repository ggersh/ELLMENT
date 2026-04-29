"""ELLMENT — E-2D Large Language Model Entity configuration."""
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    APP_NAME = "ELLMENT"
    SECRET_KEY = os.environ.get("SECRET_KEY", "ellment-dev-key-change-in-prod")
    DATABASE = os.path.join(BASE_DIR, "instance", "ellment.db")
    CORPUS_DIR = os.path.join(BASE_DIR, "corpus")
    DEBUG = True
