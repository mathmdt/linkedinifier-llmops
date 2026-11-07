import os

from dotenv import load_dotenv

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_REGION = os.getenv("GCP_REGION")
GCP_BUCKET_NAME = os.getenv("GCP_BUCKET_NAME")
BQ_DATASET = os.getenv("BQ_DATASET")

KAGGLE_DATASET = "shreyasajal/linkedin-influencers-data"
KAGGLE_FILE = "influencers_data.csv"

# Session 1 - dataset
RAW_POSTS_PATH = "data/raw/influencers_data.csv"
CLEAN_POSTS_PATH = "data/processed/posts_clean.csv"
MIN_POST_CHARS = 300
MAX_POST_CHARS = 1400
N_POSTS = 3000
MAX_AUTHOR_SHARE = 0.10
