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

# Session 2 - pipeline (data v2 since 2026-11-09: synthetic absurd posts, see ABSURD_* below)
RAW_DATASET_URI_V1 = f"gs://{GCP_BUCKET_NAME}/{GCS_PAIRS_BLOB}"
PIPELINE_ROOT_PATH = f"gs://{GCP_BUCKET_NAME}/linkedinifier/vertexai-pipeline-root/"
PIPELINE_NAME = "linkedinifier-training-pipeline"
TRAIN_TEST_SPLIT_RATIO = 0.1

# Session 4 - serving
MODEL_DISPLAY_NAME = "linkedinifier-phi3"
ENDPOINT_DISPLAY_NAME = "linkedinifier-endpoint"
# Pre-built Hugging Face container: same transformers version (4.46) as the fine-tuning
SERVING_CONTAINER_IMAGE_URI = (
    "us-docker.pkg.dev/deeplearning-platform-release/gcr.io/"
    "huggingface-pytorch-inference-cu121.2-3.transformers.4-46.ubuntu2204.py311"
)
SERVING_MACHINE_TYPE = "n1-standard-8"
SERVING_ACCELERATOR_TYPE = "NVIDIA_TESLA_T4"  # the fp16 model (~7.6 GB) fits in the 16 GB of a T4
GCP_ENDPOINT_ID = os.getenv("GCP_ENDPOINT_ID")
ENDPOINT_URL = (
    f"https://{GCP_REGION}-aiplatform.googleapis.com/v1/projects/{GCP_PROJECT_ID}"
    f"/locations/{GCP_REGION}/endpoints/{GCP_ENDPOINT_ID}:predict"
)

# Session 4 - output fixes (input / output limits, decoding anti-loop)
MAX_INPUT_WORDS = 30  # training facts have 19 words at most
MAX_INPUT_CHARS = 200
MAX_NEW_TOKENS = 350  # real posts: ~170 tokens on average, 355 at p99
REPETITION_PENALTY_GENERATED = 1.1  # GeneratedOnlyRepetitionPenalty, generated tokens only

# Data v2 - synthetic absurd posts (fact -> post, generated with Gemini)
ABSURD_FACTS_JSONL_PATH = "data/processed/absurd_facts.jsonl"
ABSURD_PAIRS_JSONL_PATH = "data/processed/absurd_pairs.jsonl"
ABSURD_PAIRS_CSV_PATH = "data/processed/absurd_pairs.csv"
ABSURD_TEMPERATURE = 1.0  # diversity of facts and posts
ABSURD_FEW_SHOT = 6  # positive examples drawn per post prompt (out of 10)
ABSURD_GCS_BLOB = "linkedinifier/absurd_pairs.csv"
ABSURD_BQ_TABLE = "absurd_pairs"
RAW_DATASET_URI = f"gs://{GCP_BUCKET_NAME}/{ABSURD_GCS_BLOB}"  # dataset used by the training pipeline
