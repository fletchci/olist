import pandas as pd
from pathlib import Path

dir_path = Path(__file__).resolve().parents[1] / "data"


def load_data(dir_path=dir_path):
    orders = pd.read_csv(dir_path / "olist_orders_dataset.csv")
    order_items = pd.read_csv(dir_path / "olist_order_items_dataset.csv")
    customers = pd.read_csv(dir_path / "olist_customers_dataset.csv")
    sellers = pd.read_csv(dir_path / "olist_sellers_dataset.csv")
    geolocation = pd.read_csv(dir_path / "olist_geolocation_dataset.csv")
    products = pd.read_csv(dir_path / "olist_products_dataset.csv")

    datasets = {"orders": orders,
                "order_items": order_items,
                "customers": customers,
                "sellers": sellers,
                "geolocation": geolocation,
                "products": products}

    return datasets


def prepare_orders(orders):
    orders = orders.copy()

    date_columns = ["order_purchase_timestamp", "order_approved_at",
                    "order_delivered_carrier_date", "order_delivered_customer_date",
                    "order_estimated_delivery_date"]

    for column in date_columns:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    invalid_delivery = orders["order_delivered_customer_date"] < orders["order_purchase_timestamp"]

    valid_orders = orders[
        (orders["order_status"] == "delivered") & orders["order_delivered_customer_date"].notna()
        & orders["order_purchase_timestamp"].notna()
        & orders["order_estimated_delivery_date"].notna()
        & ~invalid_delivery
        & (orders["order_estimated_delivery_date"].dt.normalize()
           >= orders["order_purchase_timestamp"].dt.normalize())].copy()

    valid_orders["delivery_days"] = (
        valid_orders["order_delivered_customer_date"].dt.normalize()
        - valid_orders["order_purchase_timestamp"].dt.normalize()).dt.days

    return valid_orders