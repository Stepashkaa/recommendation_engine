import os
from dotenv import load_dotenv

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "tour_agency_sii")
DB_USER = os.getenv("DB_USER", "postgres")

# ✅ поддерживаем оба варианта .env: DB_PASS или DB_PASSWORD
DB_PASS = os.getenv("DB_PASS") or os.getenv("DB_PASSWORD", "1234")

ENGINE_PORT = int(os.getenv("ENGINE_PORT", "8090"))

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
