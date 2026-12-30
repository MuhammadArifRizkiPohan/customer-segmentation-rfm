"""Konfigurasi proyek, path file, parameter model, dan metadata segmen."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = RAW_DATA_DIR / "Online_Retail.xlsx"
PROCESSED_RFM_PATH = PROCESSED_DATA_DIR / "rfm_clustered.csv"
ELBOW_SILHOUETTE_PATH = PROCESSED_DATA_DIR / "elbow_silhouette.csv"

SCALER_PATH = MODELS_DIR / "scaler.joblib"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
PCA_MODEL_PATH = MODELS_DIR / "pca_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
)

FEATURE_COLS = ["Recency", "Frequency", "Monetary"]
OPTIMAL_K = 4
RANDOM_STATE = 42
K_RANGE = list(range(2, 11))
EXPECTED_CUSTOMERS = 4338

# Canonical persona mapping sesuai PDF Capstone Project AC-06 (A25-CS334)
SEGMENT_INFO = {
    0: {
        "name": "Active Regular",
        "color": "#6366F1",
        "badge": "Active Regular",
        "icon": "💠",
        "description": "Pelanggan aktif dengan transaksi dan nilai belanja stabil/moderat.",
        "characteristics": [
            "Recency sedang (aktif berbelanja)",
            "Frequency sedang / moderat",
            "Monetary sedang",
            "Pelanggan stabil dengan engagement rutin",
        ],
        "strategies": [
            ("🎁", "Loyalty program dengan point reward"),
            ("🛍️", "Cross-selling dan bundling packages"),
            ("📧", "Email marketing untuk repeat purchase"),
            ("⭐", "Exclusive member offers monthly"),
        ],
        "primary_strategy": "Loyalty program & rewards, cross-selling dan bundling, email marketing repeat purchase",
    },
    1: {
        "name": "At Risk",
        "color": "#EF4444",
        "badge": "At Risk",
        "icon": "⚠️",
        "description": "Pelanggan yang sudah lama tidak bertransaksi dan berisiko churn.",
        "characteristics": [
            "Recency tinggi (lama tidak belanja)",
            "Frequency rendah",
            "Monetary rendah",
            "Pelanggan yang mulai tidak aktif",
        ],
        "strategies": [
            ("🎯", "Win-back campaign & diskon terbatas"),
            ("🔔", "Personalized reminder melalui email/notifikasi"),
            ("⚡", "Flash sale & re-engagement campaign"),
            ("📝", "Survei feedback untuk memahami penurunan aktivitas"),
        ],
        "primary_strategy": "Win-back campaign & diskon terbatas, personalized reminder, flash sale & re-engagement",
    },
    2: {
        "name": "VIP / Big Spender",
        "color": "#10B981",
        "badge": "VIP / Big Spender",
        "icon": "👑",
        "description": "Pelanggan paling bernilai dengan frekuensi dan total belanja tertinggi.",
        "characteristics": [
            "Recency sangat rendah (sangat aktif)",
            "Frequency sangat tinggi",
            "Monetary tertinggi (top spender)",
            "Pelanggan paling berharga",
        ],
        "strategies": [
            ("💎", "VIP loyalty & exclusive access"),
            ("🛎️", "Premium customer service"),
            ("💌", "Invitation-only promotions"),
            ("🚀", "Early access produk baru & personal account manager"),
        ],
        "primary_strategy": "VIP loyalty & exclusive access, premium customer service, invitation-only promotions",
    },
    3: {
        "name": "Loyalist",
        "color": "#F59E0B",
        "badge": "Loyalist",
        "icon": "🌟",
        "description": "Pelanggan setia dengan pembelian rutin dan kontribusi revenue besar.",
        "characteristics": [
            "Recency rendah (konsisten aktif)",
            "Frequency cukup tinggi",
            "Monetary besar",
            "Pelanggan setia & sustainable",
        ],
        "strategies": [
            ("📈", "Upselling & premium recommendation"),
            ("🤝", "Referral & repeat order incentives"),
            ("🚚", "Priority service & shipping"),
            ("🏆", "Tier upgrade rewards menuju VIP"),
        ],
        "primary_strategy": "Upselling & premium recommendation, referral & repeat order incentives, priority service & shipping",
    },
}
