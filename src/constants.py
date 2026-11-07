import os

from dotenv import load_dotenv

load_dotenv()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_REGION = os.getenv("GCP_REGION")
GCP_BUCKET_NAME = os.getenv("GCP_BUCKET_NAME")
BQ_DATASET = os.getenv("BQ_DATASET")

KAGGLE_DATASET = "shreyasajal/linkedin-influencers-data"
KAGGLE_FILE = "influencers_data.csv"
