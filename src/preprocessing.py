"""Modul pembersihan data transaksi dan feature engineering RFM."""

import logging
import pandas as pd

from src.config import EXPECTED_CUSTOMERS

logger = logging.getLogger(__name__)


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Membersihkan transaksi mentah Online Retail dan mengembalikan audit stats."""
    initial_rows = int(len(df))
    cleaned = df.copy()

    # 1. Hapus transaksi tanpa CustomerID
    missing_customer_mask = cleaned["CustomerID"].isna()
    missing_customer_rows = int(missing_customer_mask.sum())
    cleaned = cleaned.loc[~missing_customer_mask].copy()

    # 2. Hapus transaksi pembatalan / retur (InvoiceNo diawali 'C')
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str).str.strip()
    cancelled_mask = cleaned["InvoiceNo"].str.startswith("C")
    cancelled_rows = int(cancelled_mask.sum())
    cleaned = cleaned.loc[~cancelled_mask].copy()

    # 3. Hapus Quantity <= 0 atau UnitPrice <= 0
    invalid_qty_price_mask = (cleaned["Quantity"] <= 0) | (cleaned["UnitPrice"] <= 0)
    invalid_qty_price_rows = int(invalid_qty_price_mask.sum())
    cleaned = cleaned.loc[~invalid_qty_price_mask].copy()

    # 4. Konversi tipe data & buat fitur TotalPrice
    cleaned["CustomerID"] = cleaned["CustomerID"].astype(int)
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"])
    cleaned["TotalPrice"] = cleaned["Quantity"] * cleaned["UnitPrice"]

    final_rows = int(len(cleaned))
    unique_customers = int(cleaned["CustomerID"].nunique())
    unique_invoices = int(cleaned["InvoiceNo"].nunique())

    if unique_customers != EXPECTED_CUSTOMERS:
        logger.warning(
            "Jumlah pelanggan unik (%d) berbeda dari ekspektasi PDF (%d).",
            unique_customers,
            EXPECTED_CUSTOMERS,
        )

    stats = {
        "initial_rows": initial_rows,
        "missing_customer_id_rows": missing_customer_rows,
        "cancelled_invoice_rows": cancelled_rows,
        "non_positive_qty_or_price_rows": invalid_qty_price_rows,
        "final_rows": final_rows,
        "rows_removed": initial_rows - final_rows,
        "pct_retained": round((final_rows / initial_rows) * 100, 2) if initial_rows else 0.0,
        "unique_customers": unique_customers,
        "unique_invoices": unique_invoices,
        "date_min": str(cleaned["InvoiceDate"].min()),
        "date_max": str(cleaned["InvoiceDate"].max()),
        "total_revenue": round(float(cleaned["TotalPrice"].sum()), 2),
    }

    return cleaned, stats


def compute_rfm(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Menghitung metrik RFM (Recency, Frequency, Monetary) per CustomerID."""
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)

    logger.info(
        "RFM selesai dihitung untuk %d pelanggan (snapshot date: %s).",
        len(rfm),
        snapshot_date.date(),
    )
    return rfm, snapshot_date
