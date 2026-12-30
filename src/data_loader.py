"""Modul pengunduhan dan pemuatan dataset UCI Online Retail."""

from pathlib import Path
import logging
import pandas as pd
import requests

from src.config import RAW_DATA_PATH, UCI_DATASET_URL

logger = logging.getLogger(__name__)


def download_dataset(
    url: str = UCI_DATASET_URL,
    dest_path: Path = RAW_DATA_PATH,
    force: bool = False,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Mengunduh file Online Retail.xlsx dari UCI Machine Learning Repository."""
    dest_path = Path(dest_path)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        logger.info("Dataset sudah tersedia di %s (%.2f MB).", dest_path, dest_path.stat().st_size / 1e6)
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".xlsx.part")

    logger.info("Mengunduh dataset dari %s ...", url)
    headers = {"User-Agent": "Mozilla/5.0"}
    with requests.get(url, stream=True, timeout=120, headers=headers) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        with open(tmp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        if total_bytes and downloaded < total_bytes:
            raise IOError(f"Unduhan tidak lengkap: {downloaded} / {total_bytes} bytes")

    tmp_path.replace(dest_path)
    logger.info("Dataset selesai diunduh ke %s (%.2f MB).", dest_path, dest_path.stat().st_size / 1e6)
    return dest_path


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Memuat dataset mentah Online Retail ke dalam DataFrame."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        download_dataset(dest_path=path)

    logger.info("Membaca file Excel %s ...", path)
    df = pd.read_excel(path, engine="openpyxl")
    logger.info("Data mentah berhasil dimuat: %d baris, %d kolom.", df.shape[0], df.shape[1])
    return df
