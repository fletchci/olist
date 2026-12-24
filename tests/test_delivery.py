import pandas as pd
import pytest
from src.evaluate import baseline, metrics, split
from src.features import calculate_history


def test_history():
    dates = pd.to_datetime(['2018-01-01', '2018-01-01', '2018-01-03', '2018-01-06'])
    events = pd.DataFrame({'route': ['a', 'a', 'a', 'b'], 'delivery_days': [4, 8, 24, 30]})
    events['order_delivered_customer_date'] = dates
    times = pd.to_datetime(['2018-01-01', '2018-01-03', '2018-01-04', '2018-01-05'])
    orders = pd.DataFrame({'route': ['a', 'a', 'a', 'b'], 'order_purchase_timestamp': times})
    history = calculate_history(events, orders, 'route')
    assert history.history_count.tolist() == [0, 2, 3, 0]
    assert history.history_mean_days.iloc[1] == 6
    assert history.history_mean_days.iloc[2] == 12


def test_split():
    dates = ['2017-10-01', '2017-11-17', '2018-01-01', '2018-03-01', '2018-04-16', '2018-07-15']
    data = pd.DataFrame({'order_purchase_timestamp': pd.to_datetime(dates)})
    data['order_delivered_customer_date'] = data.order_purchase_timestamp + pd.Timedelta(days=5)
    train, calibration, test = split(data)
    assert train.index.tolist() == [0]
    assert calibration.index.tolist() == [2]
    assert test.index.tolist() == [4]
    data.loc[2, 'order_delivered_customer_date'] = pd.Timestamp('2018-04-16')
    assert split(data)[1].empty


def test_fallback():
    train = pd.DataFrame({'route': ['a'] * 40 + ['b'] * 40, 'customer_state': ['x'] * 80})
    train['delivery_days'] = [5] * 40 + [9] * 40
    test = pd.DataFrame({'route': ['a', 'c', 'd'], 'customer_state': ['x', 'x', 'y']})
    assert baseline(train, test).tolist() == [5, 9, 9]


def test_promises():
    result = metrics(pd.Series([5, 7, 9]), pd.Series([5, 8, 5]))
    assert result['days'] == 6
    assert result['late'] == 1
    assert result['on_time'] == pytest.approx(200 / 3)
