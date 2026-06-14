import os
import zipfile
import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

EXPECTED_FILES = [
    "sales_train_evaluation.csv",
    "calendar.csv",
    "sell_prices.csv"
]

def check_kaggle_credentials():
    """Verify that Kaggle credentials exist."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    access_token = Path.home() / ".kaggle" / "access_token"
    if not kaggle_json.exists() and not access_token.exists():
        raise FileNotFoundError(
            "Kaggle API credentials not found. Please set up ~/.kaggle/kaggle.json or ~/.kaggle/access_token."
        )

def download_m5_data(competition_name: str, download_dir: str):
    """Download and extract M5 dataset using Kaggle API, skipping if already present."""
    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    # Check if all expected files already exist — fast cache path
    all_exist = all((download_dir / f).exists() for f in EXPECTED_FILES)
    if all_exist:
        logger.info(f"All expected raw files already present in {download_dir}. Skipping download.")
        return

    # Check for a pre-downloaded zip in the raw directory
    zip_path = download_dir / f"{competition_name}.zip"
    if zip_path.exists():
        logger.info(f"Found existing zip {zip_path}, extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(download_dir)
        logger.info("Extraction complete.")
        return

    check_kaggle_credentials()

    logger.info(f"Downloading {competition_name} to {download_dir}...")
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", competition_name, "-p", str(download_dir)],
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as e:
        logger.error(f"Kaggle download failed: {e.stderr}")
        raise

    if zip_path.exists():
        logger.info(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(download_dir)
        os.remove(zip_path)
        logger.info("Extraction complete. Removed zip file.")
    else:
        logger.warning("Zip file not found after download. Check if files were downloaded individually.")
