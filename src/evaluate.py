import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.data import load_data, prepare_orders
from src.train import build_dataset

root = Path(__file__).resolve().parents[1]


def split(data):
    purchase = data.order_purchase_timestamp
    delivery = data.order_delivered_customer_date
    train = (purchase < '2017-11-17') & (delivery < '2018-01-01')
    calibration = (purchase >= '2018-01-01') & (purchase < '2018-03-01') & (delivery < '2018-04-16')
    test = (purchase >= '2018-04-16') & (purchase < '2018-07-15') & (delivery < '2018-09-01')
    return data[train], data[calibration], data[test]


def baseline(train, orders):
    routes = train.groupby('route').delivery_days
    states = train.groupby('customer_state').delivery_days
    by_route = routes.quantile(0.9)[routes.size() >= 40]
    by_state = states.quantile(0.9)[states.size() >= 40]
    days = orders.route.map(by_route).fillna(orders.customer_state.map(by_state))
    return days.fillna(train.delivery_days.quantile(0.9))


def metrics(actual, promise):
    late = actual > promise
    return {'orders': len(actual), 'days': promise.mean(), 'on_time': 100 * (~late).mean(), 'late': int(late.sum())}


def compare(data, model, meta):
    train, calibration, test = split(data)
    if train.order_delivered_customer_date.max() >= calibration.order_purchase_timestamp.min():
        raise ValueError('периоды обучения и калибровки пересекаются')
    if calibration.order_delivered_customer_date.max() >= test.order_purchase_timestamp.min():
        raise ValueError('периоды калибровки и теста пересекаются')
    features = meta['best_features']
    pred = model.predict(calibration[features])
    correction = (calibration.delivery_days - pred).quantile(0.9)
    if not np.isclose(correction, meta['catboost_correction_v2']):
        raise ValueError('поправка не совпадает с сохранённой моделью')
    base_shift = (calibration.delivery_days - baseline(train, calibration)).quantile(0.9)
    base = np.ceil(baseline(train, test) + base_shift).clip(lower=0)
    days = np.ceil(model.predict(test[features]) + correction).clip(min=0)
    actual = test.delivery_days
    results = {'olist': metrics(actual, test.estimated_days), 'baseline': metrics(actual, base)}
    results['catboost_v2'] = metrics(actual, days)
    return pd.DataFrame(results).T


def evaluate():
    datasets = load_data()
    orders = prepare_orders(datasets['orders'])
    dates = orders.order_estimated_delivery_date.dt.normalize()
    orders['estimated_days'] = (dates - orders.order_purchase_timestamp.dt.normalize()).dt.days
    data = build_dataset(datasets)
    data = data.merge(orders[['order_id', 'estimated_days']], on='order_id', validate='one_to_one')
    model = CatBoostRegressor()
    model.load_model(str(root / 'models/catboost_v2.cbm'))
    meta = json.loads((root / 'models/metadata.json').read_text(encoding='utf-8'))
    results = compare(data, model, meta)
    print(results.round(4))
    return results


if __name__ == '__main__':
    evaluate()
