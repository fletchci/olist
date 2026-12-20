import pandas as pd
import numpy as np

features = ["seller_state", "customer_state", "route", "items_count",
            "sellers_count", "total_price", "purchase_weekday", "purchase_month"]

cat_features = ["seller_state", "customer_state", "route"]


def get_seller_state(states):
    unique_states = states.dropna().unique()

    if len(unique_states) > 1:
        return "MULTI"

    if states.isna().any() or len(unique_states) == 0:
        return "UNKNOWN"

    return unique_states[0]


def build_base_features(orders, order_items, customers, sellers):
    items_with_sellers = order_items.merge(
        sellers[["seller_id", "seller_state"]],
        on="seller_id", how="left", validate="many_to_one")

    order_features = items_with_sellers.groupby("order_id").agg(
        items_count=("order_item_id", "size"),
        sellers_count=("seller_id", "nunique"),
        total_price=("price", "sum"),
        seller_state=("seller_state", get_seller_state)).reset_index()

    dataset = orders.merge(order_features, on="order_id", how="left", validate="one_to_one")

    dataset = dataset.merge(customers[["customer_id", "customer_state"]],
                            on="customer_id", how="left", validate="many_to_one")

    dataset["seller_state"] = dataset["seller_state"].fillna("UNKNOWN")
    dataset["customer_state"] = dataset["customer_state"].fillna("UNKNOWN")

    dataset["route"] = dataset["seller_state"] + "_" + dataset["customer_state"]
    dataset["purchase_weekday"] = dataset["order_purchase_timestamp"].dt.dayofweek
    dataset["purchase_month"] = dataset["order_purchase_timestamp"].dt.month

    return dataset[["order_id"] + features]

def prepare_geolocation(geolocation):
    geo_clean = geolocation.drop_duplicates().copy()
    geo_clean = geo_clean[geo_clean["geolocation_lat"].between(-36, 7)
                          & geo_clean["geolocation_lng"].between(-76, -25)]

    geo_zip = geo_clean.groupby("geolocation_zip_code_prefix").agg(
        lat=("geolocation_lat", "median"),
        lng=("geolocation_lng", "median")).reset_index()

    return geo_zip


def haversine(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2)**2

    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def build_distance_features(orders, order_items, customers, sellers, geo_zip):
    customers_geo = customers.merge(geo_zip, left_on="customer_zip_code_prefix",
                                    right_on="geolocation_zip_code_prefix",
                                    how="left", validate="many_to_one")

    customers_geo = customers_geo.rename(columns={"lat": "customer_lat", "lng": "customer_lng"})

    sellers_geo = sellers.merge(geo_zip, left_on="seller_zip_code_prefix",
                                right_on="geolocation_zip_code_prefix",
                                how="left", validate="many_to_one")

    sellers_geo = sellers_geo.rename(columns={"lat": "seller_lat", "lng": "seller_lng"})

    order_geo = order_items[["order_id", "seller_id"]].drop_duplicates()

    order_geo = order_geo.merge(orders[["order_id", "customer_id"]],
                                on="order_id", how="left", validate="many_to_one")

    order_geo = order_geo.merge(customers_geo[["customer_id", "customer_lat", "customer_lng"]],
                                on="customer_id", how="left", validate="many_to_one")

    order_geo = order_geo.merge(sellers_geo[["seller_id", "seller_lat", "seller_lng"]],
                                on="seller_id", how="left", validate="many_to_one")

    order_geo["distance_km"] = haversine(
        order_geo["seller_lat"], order_geo["seller_lng"],
        order_geo["customer_lat"], order_geo["customer_lng"])

    distance_features = order_geo.groupby("order_id").agg(
        mean_distance_km=("distance_km", "mean"),
        max_distance_km=("distance_km", "max"),
        min_distance_km=("distance_km", "min"),
        missing_distance_count=("distance_km", lambda x: x.isna().sum())).reset_index()

    return distance_features


features_v2 = features + ["mean_distance_km", "max_distance_km",
                          "min_distance_km", "missing_distance_count"]

def prepare_products(products):
    product_columns = ["product_id", "product_category_name", "product_weight_g",
                       "product_length_cm", "product_height_cm", "product_width_cm"]

    product_features = products[product_columns].copy()

    product_features["product_volume_cm3"] = (
        product_features["product_length_cm"]
        * product_features["product_width_cm"]
        * product_features["product_height_cm"])

    return product_features


def build_product_features(order_items, product_features):
    items_with_products = order_items.merge(product_features, on="product_id",
                                            how="left", validate="many_to_one")

    order_product_features = items_with_products.groupby("order_id").agg(
        total_weight_g=("product_weight_g", lambda x: x.sum(min_count=1)),
        mean_weight_g=("product_weight_g", "mean"),
        max_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("product_volume_cm3", lambda x: x.sum(min_count=1)),
        max_volume_cm3=("product_volume_cm3", "max"),
        category_count=("product_category_name", "nunique"),
        missing_weight_count=("product_weight_g", lambda x: x.isna().sum()),
        missing_volume_count=("product_volume_cm3", lambda x: x.isna().sum())).reset_index()

    return order_product_features


product_feature_names = ["total_weight_g", "mean_weight_g", "max_weight_g",
                         "total_volume_cm3", "max_volume_cm3", "category_count",
                         "missing_weight_count", "missing_volume_count"]

features_v2 = features_v2 + product_feature_names

def calculate_history(events, queries, key):
    history = events.groupby([key, "order_delivered_customer_date"], as_index=False).agg(
        delivery_sum=("delivery_days", "sum"),
        delivery_count=("delivery_days", "size"))

    history = history.sort_values("order_delivered_customer_date")
    history["history_count"] = history.groupby(key)["delivery_count"].cumsum()
    history["history_sum"] = history.groupby(key)["delivery_sum"].cumsum()
    history["history_mean_days"] = history["history_sum"] / history["history_count"]

    result = pd.merge_asof(
        queries.sort_values("order_purchase_timestamp"),
        history.sort_values("order_delivered_customer_date"),
        left_on="order_purchase_timestamp",
        right_on="order_delivered_customer_date",
        by=key, direction="backward", allow_exact_matches=False)

    result["history_count"] = result["history_count"].fillna(0).astype(int)

    return result

def prepare_history(valid_orders, order_items, dataset):
    seller_orders = order_items[["order_id", "seller_id"]].drop_duplicates()

    seller_events = seller_orders.merge(
        valid_orders[["order_id", "order_delivered_customer_date", "delivery_days"]],
        on="order_id", how="inner", validate="many_to_one")

    route_events = dataset[["order_id", "route"]].merge(
        valid_orders[["order_id", "order_delivered_customer_date", "delivery_days"]],
        on="order_id", how="inner", validate="one_to_one")

    return seller_events, route_events

def build_history_features(orders, order_items, dataset_v2, seller_events, route_events):
    seller_orders = order_items[["order_id", "seller_id"]].drop_duplicates()

    seller_queries = seller_orders.merge(
        orders[["order_id", "order_purchase_timestamp"]],
        on="order_id", how="inner", validate="many_to_one")

    seller_history = calculate_history(seller_events, seller_queries, "seller_id")

    seller_history_features = seller_history.groupby("order_id").agg(
        seller_history_mean_days=("history_mean_days", "mean"),
        seller_history_max_days=("history_mean_days", "max"),
        seller_history_min_count=("history_count", "min"),
        sellers_without_history=("history_count", lambda x: (x == 0).sum())).reset_index()

    route_queries = dataset_v2[["order_id", "route"]].merge(
        orders[["order_id", "order_purchase_timestamp"]],
        on="order_id", how="inner", validate="one_to_one")

    route_history = calculate_history(route_events, route_queries, "route")

    route_history_features = route_history[["order_id", "history_count", "history_mean_days"]].rename(columns={
        "history_count": "route_history_count",
        "history_mean_days": "route_history_mean_days"})

    history_features = orders[["order_id"]].merge(
        seller_history_features, on="order_id", how="left", validate="one_to_one")

    history_features = history_features.merge(
        route_history_features, on="order_id", how="left", validate="one_to_one")

    return history_features


history_feature_names = ["seller_history_mean_days", "seller_history_max_days",
                         "seller_history_min_count", "sellers_without_history",
                         "route_history_count", "route_history_mean_days"]

features_v2 = features_v2 + history_feature_names
