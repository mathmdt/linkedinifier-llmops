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
MAX_AUTHOR_SHARE = 0.05

# Session 1 - input generation (Gemini on Vertex AI)
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_LOCATION = "global"  # gemini-3.8-flash is not served in europe-west2
GEMINI_TEMPERATURE = 0.7
# Public list prices in USD per 1M tokens (check cloud.google.com/vertex-ai/generative-ai/pricing)
GEMINI_PRICE_INPUT_PER_M = 0.75
GEMINI_PRICE_OUTPUT_PER_M = 3.75
PAIRS_JSONL_PATH = "data/processed/pairs.jsonl"
PAIRS_CSV_PATH = "data/processed/linkedin_pairs.csv"

# Session 1 - upload
GCS_PAIRS_BLOB = "linkedinifier/linkedin_pairs.csv"
BQ_PAIRS_TABLE = "linkedin_pairs"

# Session 2 - pipeline
RAW_DATASET_URI = f"gs://{GCP_BUCKET_NAME}/{GCS_PAIRS_BLOB}"
PIPELINE_ROOT_PATH = f"gs://{GCP_BUCKET_NAME}/linkedinifier/vertexai-pipeline-root/"
PIPELINE_NAME = "linkedinifier-training-pipeline"
TRAIN_TEST_SPLIT_RATIO = 0.1
