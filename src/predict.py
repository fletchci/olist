from pathlib import Path
import json
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor

from Olist.src.data import load_data, prepare_orders
from Olist.src.features import (
    build_base_features, prepare_geolocation, build_distance_features,
    prepare_products, build_product_features, prepare_history,
    build_history_features)


def load_prediction_data():
    model_dir = Path(__file__).resolve().parents[1] / "models"

    model_v2 = CatBoostRegressor()
    model_v2.load_model(str(model_dir / "catboost_v2.cbm"))

    with open(model_dir / "metadata.json", encoding="utf-8") as file:
        metadata = json.load(file)

    datasets = load_data()
    valid_orders = prepare_orders(datasets["orders"])

    dataset = build_base_features(
        valid_orders, datasets["order_items"],
        datasets["customers"], datasets["sellers"])

    geo_zip = prepare_geolocation(datasets["geolocation"])
    product_features = prepare_products(datasets["products"])

    seller_events, route_events = prepare_history(
        valid_orders, datasets["order_items"], dataset)

    return {"model_v2": model_v2,
            "metadata": metadata,
            "sellers": datasets["sellers"],
            "geo_zip": geo_zip,
            "product_features": product_features,
            "seller_events": seller_events,
            "route_events": route_events}

def predict_delivery(customer_state, customer_zip_code_prefix,
                     purchase_timestamp, items, prediction_data):
    if not items:
        raise ValueError("заказ должен содержать хотя бы один товар")

    purchase_timestamp = pd.Timestamp(purchase_timestamp)

    orders = pd.DataFrame([{
        "order_id": "new_order",
        "customer_id": "new_customer",
        "order_purchase_timestamp": purchase_timestamp}])

    customers = pd.DataFrame([{
        "customer_id": "new_customer",
        "customer_state": customer_state,
        "customer_zip_code_prefix": customer_zip_code_prefix}])

    order_items = pd.DataFrame(items)
    order_items["order_id"] = "new_order"
    order_items["order_item_id"] = range(1, len(order_items) + 1)

    sellers = prediction_data["sellers"]
    geo_zip = prediction_data["geo_zip"]
    product_features = prediction_data["product_features"]

    dataset = build_base_features(orders, order_items, customers, sellers)

    distance_features = build_distance_features(
        orders, order_items, customers, sellers, geo_zip)

    dataset_v2 = dataset.merge(distance_features, on="order_id",
                               how="left", validate="one_to_one")

    order_product_features = build_product_features(order_items, product_features)

    dataset_v2 = dataset_v2.merge(order_product_features, on="order_id",
                                  how="left", validate="one_to_one")

    history_features = build_history_features(
        orders, order_items, dataset_v2,
        prediction_data["seller_events"], prediction_data["route_events"])

    dataset_v2 = dataset_v2.merge(history_features, on="order_id",
                                  how="left", validate="one_to_one")

    model_v2 = prediction_data["model_v2"]
    metadata = prediction_data["metadata"]

    best_features = metadata["best_features"]
    catboost_correction_v2 = metadata["catboost_correction_v2"]

    prediction = model_v2.predict(dataset_v2[best_features])[0]

    promised_days = max(0, int(np.ceil(prediction + catboost_correction_v2)))
    promised_date = purchase_timestamp.normalize() + pd.Timedelta(days=promised_days)

    return {"promised_days": promised_days,
            "promised_date": promised_date.strftime("%Y-%m-%d")}

