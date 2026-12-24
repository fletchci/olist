with valid as (
    select order_id, order_purchase_timestamp as bought, order_delivered_customer_date as delivered,
           date(order_estimated_delivery_date) as promised
    from orders
    where order_status = 'delivered'
      and order_delivered_customer_date >= order_purchase_timestamp
      and date(order_estimated_delivery_date) >= date(order_purchase_timestamp)
),
periods as (
    select *,
           case
               when bought < '2017-11-17' and delivered < '2018-01-01' then 'train'
               when bought >= '2018-01-01' and bought < '2018-03-01' and delivered < '2018-04-16' then 'calibration'
               when bought >= '2018-04-16' and bought < '2018-07-15' and delivered < '2018-09-01' then 'test'
           end as sample
    from valid
)
select sample, count(distinct order_id) as orders,
       avg(julianday(promised) - julianday(date(bought))) as days,
       100.0 * avg(case when date(delivered) <= promised then 1 else 0 end) as on_time,
       sum(case when date(delivered) > promised then 1 else 0 end) as late
from periods
where sample is not null
group by sample
order by min(bought)
