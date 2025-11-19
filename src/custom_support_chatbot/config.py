import os

# ---------------------------------------------------------------------
# BASE DIRECTORIES
# ---------------------------------------------------------------------
# Path to the current module directory (src/custom_support_chatbot)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Root project directory (one level up: src/)
ROOT_DIR = os.path.dirname(BASE_DIR)

# Data directory (src/custom_support_chatbot/data)
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# DATABASE CONFIGURATION
# ---------------------------------------------------------------------
DB_URL = "https://storage.googleapis.com/benchmarks-artifacts/travel-db/travel2.sqlite"

LOCAL_DB = os.path.join(DATA_DIR, "travel2.sqlite")
BACKUP_DB = os.path.join(DATA_DIR, "travel2.backup.sqlite")

# ---------------------------------------------------------------------
# LOGGING / MODEL / CACHE PATHS
# ---------------------------------------------------------------------
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "app.log")

MODEL_NAME = "nomic-embed-text"
EMBEDDING_CACHE = os.path.join(DATA_DIR, "embeddings_cache.json")

# ---------------------------------------------------------------------
# OPTIONAL DEBUG PRINT
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("ROOT_DIR:", ROOT_DIR)
    print("BASE_DIR:", BASE_DIR)
    print("DATA_DIR:", DATA_DIR)
    print("LOCAL_DB:", LOCAL_DB)
    print("BACKUP_DB:", BACKUP_DB)
