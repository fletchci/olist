from pathlib import Path
import json
from catboost import CatBoostRegressor

from Olist.src.data import load_data, prepare_orders
from Olist.src.features import (
    build_base_features, prepare_geolocation, build_distance_features,
    prepare_products, build_product_features, prepare_history,
    build_history_features, features_v2, cat_features)


def build_dataset(datasets):
    orders = datasets["orders"]
    order_items = datasets["order_items"]
    customers = datasets["customers"]
    sellers = datasets["sellers"]

    valid_orders = prepare_orders(orders)

    dataset = build_base_features(valid_orders, order_items, customers, sellers)

    geo_zip = prepare_geolocation(datasets["geolocation"])

    distance_features = build_distance_features(
        orders, order_items, customers, sellers, geo_zip)

    dataset_v2 = dataset.merge(distance_features, on="order_id",
                               how="left", validate="one_to_one")

    product_features = prepare_products(datasets["products"])
    order_product_features = build_product_features(order_items, product_features)

    dataset_v2 = dataset_v2.merge(order_product_features, on="order_id",
                                  how="left", validate="one_to_one")

    seller_events, route_events = prepare_history(valid_orders, order_items, dataset)

    history_features = build_history_features(
        valid_orders, order_items, dataset_v2, seller_events, route_events)

    dataset_v2 = dataset_v2.merge(history_features, on="order_id",
                                  how="left", validate="one_to_one")

    dataset_v2 = dataset_v2.merge(
        valid_orders[["order_id", "order_purchase_timestamp",
                      "order_delivered_customer_date", "delivery_days"]],
        on="order_id", validate="one_to_one")

    return dataset_v2

best_params = {"iterations": 400,
               "depth": 8,
               "learning_rate": 0.019148419778455543,
               "l2_leaf_reg": 13.35586589128071,
               "random_strength": 0.21317269379082612}

best_features = features_v2.copy()
target = "delivery_days"


def train_model(dataset_v2):
    purchase = dataset_v2["order_purchase_timestamp"]
    delivery = dataset_v2["order_delivered_customer_date"]

    train_full_v2 = dataset_v2[
        (purchase < "2017-11-17") & (delivery < "2018-01-01")].copy()

    calibration_v2 = dataset_v2[
        (purchase >= "2018-01-01") & (purchase < "2018-03-01")
        & (delivery < "2018-04-16")].copy()

    X_train_full_v2 = train_full_v2[best_features]
    y_train_full_v2 = train_full_v2[target]

    model_v2 = CatBoostRegressor(
        **best_params, loss_function="Quantile:alpha=0.9",
        random_seed=42, verbose=100, allow_writing_files=False)

    model_v2.fit(X_train_full_v2, y_train_full_v2, cat_features=cat_features)

    calibration_v2["catboost_pred_v2"] = model_v2.predict(calibration_v2[best_features])

    residuals_v2 = calibration_v2[target] - calibration_v2["catboost_pred_v2"]
    catboost_correction_v2 = residuals_v2.quantile(0.9)

    print("обучающая выборка:", len(train_full_v2))
    print("калибровочная выборка:", len(calibration_v2))
    print("поправка:", catboost_correction_v2)

    return model_v2, catboost_correction_v2
def save_model(model_v2, catboost_correction_v2):
    model_dir = Path(__file__).resolve().parents[1] / "models"
    model_dir.mkdir(exist_ok=True)

    model_v2.save_model(str(model_dir / "catboost_v2.cbm"))

    metadata = {"best_features": best_features,
                "cat_features": cat_features,
                "best_params": best_params,
                "catboost_correction_v2": float(catboost_correction_v2)}

    with open(model_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)


if __name__ == "__main__":
    datasets = load_data()
    dataset_v2 = build_dataset(datasets)
    model_v2, catboost_correction_v2 = train_model(dataset_v2)
    save_model(model_v2, catboost_correction_v2)