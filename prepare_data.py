"""Download and clean the real UCI Online Retail dataset for ShopSmart."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import requests

DATASET_URL = (
    "https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
    "master/data/retail-data/all/online-retail-dataset.csv"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV_PATH = DATA_DIR / "online_retail.csv"
CLEAN_PARQUET_PATH = DATA_DIR / "cleaned_retail.parquet"

CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Electronics & Clocks",
        (
            "CLOCK", "ALARM", "LAMP", "LIGHT", "T-LIGHT", "TEALIGHT", "LED",
            "LANTERN", "TORCH", "RADIO", "BATTERY", "USB", "PHONE", "SPEAKER",
            "CAMERA", "FAN", "CALCULATOR", "CABLE", "FAIRY", "CHANDELIER",
        ),
    ),
    (
        "Fashion & Accessories",
        (
            "BAG", "PURSE", "WALLET", "SCARF", "NECKLACE", "BRACELET", "EARRING",
            "RING", "UMBRELLA", "HAT", "GLOVE", "SOCK", "BELT", "RIBBON",
            "APRON", "SLIPPER", "LUGGAGE", "POUCH", "CHARM", "BROOCH",
        ),
    ),
    (
        "Home & Living",
        (
            "MUG", "CUP", "TEA", "COFFEE", "CAKESTAND", "PLATE", "BOWL", "JAR",
            "TIN", "BOX", "CUSHION", "FRAME", "CERAMIC", "GLASS", "TOWEL",
            "RUG", "TRAY", "GARDEN", "PLANTER", "VASE", "MIRROR", "MAT",
            "CANDLE", "HOLDER", "DOORMAT", "BOTTLE", "CUTLERY", "SPOON",
            "KITCHEN", "BASKET", "HOOK", "SIGN", "COASTER", "CABINET", "DRAWER",
        ),
    ),
]


def classify_category(description: str) -> str:
    """Map product description text to a retail category."""
    upper = str(description).upper()
    for category, keywords in CATEGORY_RULES:
        if any(kw in upper for kw in keywords):
            return category
    return "Gifts & Others"


def download_raw_dataset(dest: Path = RAW_CSV_PATH) -> Path:
    """Download the UCI Online Retail CSV if it does not already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    resp = requests.get(DATASET_URL, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def clean_retail_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw retail transactions and enrich with Category and TotalAmount."""
    required = {"InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    work = df.copy()
    work["InvoiceNo"] = work["InvoiceNo"].astype(str).str.strip()
    # Exclude credit/cancellation invoices starting with 'C'
    work = work[~work["InvoiceNo"].str.startswith("C")]

    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce")
    work["CustomerID"] = pd.to_numeric(work["CustomerID"], errors="coerce")
    work = work.dropna(subset=["CustomerID", "Description", "Quantity", "UnitPrice", "InvoiceDate"])

    work = work[(work["Quantity"] > 0) & (work["UnitPrice"] > 0)]
    work["CustomerID"] = work["CustomerID"].astype(int).astype(str)
    work["Description"] = work["Description"].astype(str).str.strip()
    work["StockCode"] = work["StockCode"].astype(str).str.strip()

    if "Country" not in work.columns:
        work["Country"] = "Unknown"
    else:
        work["Country"] = work["Country"].fillna("Unknown").astype(str).str.strip()

    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce", format="mixed")
    work = work.dropna(subset=["InvoiceDate"])

    work["TotalAmount"] = (work["Quantity"] * work["UnitPrice"]).round(2)
    work["YearMonth"] = work["InvoiceDate"].dt.to_period("M").astype(str)
    work["Category"] = work["Description"].map(classify_category)
    return work.sort_values("InvoiceDate").reset_index(drop=True)


def prepare_dataset(csv_path: Path | None = None, force: bool = False) -> pd.DataFrame:
    """Load, clean, and cache the retail dataset to Parquet."""
    if csv_path is None:
        download_raw_dataset(RAW_CSV_PATH)
        csv_path = RAW_CSV_PATH

    if not force and csv_path == RAW_CSV_PATH and CLEAN_PARQUET_PATH.exists():
        return pd.read_parquet(CLEAN_PARQUET_PATH)

    raw_df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    cleaned = clean_retail_dataframe(raw_df)
    if csv_path == RAW_CSV_PATH:
        CLEAN_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(CLEAN_PARQUET_PATH, index=False)
    return cleaned


if __name__ == "__main__":
    df = prepare_dataset(force=True)
    print(f"Cleaned rows: {len(df):,}")
    print(f"Unique customers: {df['CustomerID'].nunique():,}")
    print(f"Unique orders: {df['InvoiceNo'].nunique():,}")
    print(f"Date range: {df['InvoiceDate'].min()} -> {df['InvoiceDate'].max()}")
    print("Category revenue share:")
    cat_rev = df.groupby("Category")["TotalAmount"].sum()
    print((cat_rev / cat_rev.sum() * 100).round(2))
