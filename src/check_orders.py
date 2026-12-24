import sqlite3
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]


def check():
    orders = pd.read_csv(root / 'data/olist_orders_dataset.csv')
    query = (root / 'src/orders.sql').read_text(encoding='utf-8')
    with sqlite3.connect(':memory:') as db:
        orders.to_sql('orders', db, index=False)
        results = pd.read_sql_query(query, db, index_col='sample')
    print(results.round(4))
    sizes = pd.read_csv(root / 'cohorts.csv', index_col='sample')
    reference = pd.read_csv(root / 'comparison.csv', index_col='method')
    if not results.orders.equals(sizes.included_orders):
        raise ValueError('размеры выборок не совпадают с cohorts.csv')
    original = reference.loc['olist', ['orders', 'mean_promised_days', 'on_time_rate', 'late_count']]
    if results.loc['test'].round(6).tolist() != original.round(6).tolist():
        raise ValueError('метрики olist не совпадают с comparison.csv')


if __name__ == '__main__':
    check()
