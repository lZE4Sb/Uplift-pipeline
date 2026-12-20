"""Build pipeline-ready features from X5 (RetailHero) data.

Схема:
  - purchases трактуем как ИСТОРИЮ покупок (фичи), treatment/target — конкурсные.
  - Якорь = конец окна покупок (2019-03-19 00:00), фичи считаем назад от якоря;
    покупки после якоря отбрасываются (после фильтра по дате).
  - Строка purchases = товарная позиция, а purchase_sum = сумма ВСЕГО чека.
    Поэтому сначала сворачиваем к одному чеку (client_id, transaction_id), а
    число позиций чека храним отдельным признаком n_items.
  - Окна: последние 30 / 60 / 90 дней и всё время (all). На окно:
      n_purchases   - число чеков,
      sum_purchase  - сумма покупок (сумма чеков),
      mean_purchase - средний чек = sum_purchase / n_purchases,
      n_items       - число товарных позиций.
  - Дополнительно: recency (дней с последней покупки), демография/карта.

Выход: data/train.csv (client_id, treatment, target, признаки).
"""

from datetime import datetime, timedelta

import polars as pl

ANCHOR = datetime(2019, 3, 19)          # день после последней транзакции (2019-03-18)
WINDOWS = (30, 60, 90)                   # in days; all-time считаем отдельно
OUT_PATH = 'data/train.csv'


def build_features():
    """Собрать таблицу клиент-признаков из таблиц X5.

    Возвращает polars DataFrame со столбцами:
        client_id, treatment, target,
        age, gender, card_age_days, redeemed_before_anchor,
        days_issue_to_redeem, days_since_last_purchase,
        {n_purchases,sum_purchase,mean_purchase,n_items}_{30,60,90,all}.

    Признаки из purchases считаются только до ANCHOR (без утечки target),
    дни без выкупа/покупок — сентинелы (-1 / 0).
    """
    # --- 1. История покупок -> агрегаты по клиенту ---
    train = pl.read_csv('data/x5/uplift_train.csv.gz')
    train_ids = train.select('client_id')

    # только покупки до якоря (кап для all-окна и recency)
    purch = (
        pl.scan_csv('data/x5/purchases.csv.gz', try_parse_dates=True)
        .select(['client_id', 'transaction_id', 'transaction_datetime', 'purchase_sum'])
        .join(train_ids.lazy(), on='client_id', how='semi')
        .filter(pl.col('transaction_datetime') < pl.lit(ANCHOR))
    )

    # Сворачиваем товарные позиции в чеки: одна строка на (client_id, transaction_id).
    # purchase_sum и дата внутри пары одинаковы; число позиций -> n_items.
    checks = (
        purch.group_by(['client_id', 'transaction_id'])
        .agg(
            pl.col('transaction_datetime').first(),
            pl.col('purchase_sum').first(),
            pl.len().alias('n_items'),
        )
    )

    def in_window(days):
        lo = pl.lit(ANCHOR - timedelta(days=days))
        return (pl.col('transaction_datetime') >= lo) & (pl.col('transaction_datetime') < pl.lit(ANCHOR))

    agg_exprs = [pl.col('transaction_datetime').max().alias('last_purchase_dt')]
    for w in WINDOWS:
        m = in_window(w)
        agg_exprs.append(pl.col('transaction_id').filter(m).n_unique().alias(f'n_purchases_{w}'))
        agg_exprs.append(pl.col('purchase_sum').filter(m).sum().alias(f'sum_purchase_{w}'))
        agg_exprs.append(pl.col('n_items').filter(m).sum().alias(f'n_items_{w}'))
    agg_exprs.append(pl.col('transaction_id').n_unique().alias('n_purchases_all'))
    agg_exprs.append(pl.col('purchase_sum').sum().alias('sum_purchase_all'))
    agg_exprs.append(pl.col('n_items').sum().alias('n_items_all'))

    agg = checks.group_by('client_id').agg(agg_exprs).collect()

    # средние чеки (где чеков не было — null) и recency
    mean_exprs = []
    for w in (*WINDOWS, 'all'):
        n, s = pl.col(f'n_purchases_{w}'), pl.col(f'sum_purchase_{w}')
        mean_exprs.append(
            pl.when(n > 0).then(s / n).otherwise(None).alias(f'mean_purchase_{w}')
        )
    agg = agg.with_columns(
        (pl.lit(ANCHOR) - pl.col('last_purchase_dt')).dt.total_days()
        .alias('days_since_last_purchase')
    ).with_columns(mean_exprs).drop('last_purchase_dt')

    # --- 2. Признаки клиента/карты (только информация ДО якоря) ---
    clients = pl.read_csv('data/x5/clients.csv.gz', try_parse_dates=True).with_columns(
        (pl.lit(ANCHOR) - pl.col('first_issue_date')).dt.total_days().alias('card_age_days'),
        (
            pl.col('first_redeem_date').is_not_null()
            & (pl.col('first_redeem_date') < pl.lit(ANCHOR))
        ).cast(pl.Int8).alias('redeemed_before_anchor'),
    ).with_columns(
        pl.when(pl.col('redeemed_before_anchor') == 1)
        .then((pl.col('first_redeem_date') - pl.col('first_issue_date')).dt.total_days())
        .otherwise(None)
        .alias('days_issue_to_redeem')
    ).select([
        'client_id', 'age', 'gender', 'card_age_days',
        'redeemed_before_anchor', 'days_issue_to_redeem',
    ])

    # --- 3. Сборка итоговой таблицы ---
    features = (
        train.rename({'treatment_flg': 'treatment'})
        .join(clients, on='client_id', how='left')
        .join(agg, on='client_id', how='left')
    )

    # клиенты без покупок в окне -> нули в count/sum/n_items (mean остаётся null)
    zero_fill = [
        f'{p}_{w}'
        for w in (*WINDOWS, 'all')
        for p in ('n_purchases', 'sum_purchase', 'n_items')
    ]
    features = features.with_columns([pl.col(c).fill_null(0) for c in zero_fill])

    # NaN в days_issue_to_redeem = "не выкупался до якоря" -> сентинел -1.
    # (econml-лирнеры не переваривают NaN; флаг redeemed_before_anchor это дублирует.)
    features = features.with_columns(
        pl.col('days_issue_to_redeem').fill_null(-1)
    )

    # порядок колонок
    order = (
        ['client_id', 'treatment', 'target', 'age', 'gender',
         'card_age_days', 'redeemed_before_anchor', 'days_issue_to_redeem',
         'days_since_last_purchase']
        + [f'n_purchases_{w}' for w in WINDOWS]
        + [f'sum_purchase_{w}' for w in WINDOWS]
        + [f'mean_purchase_{w}' for w in WINDOWS]
        + [f'n_items_{w}' for w in WINDOWS]
        + ['n_purchases_all', 'sum_purchase_all', 'mean_purchase_all', 'n_items_all']
    )
    features = features.select(order)
    return features


def main():
    """Собрать признаки X5 и сохранить их в data/train.csv."""
    features = build_features()
    features.write_csv(OUT_PATH)

    print('saved', OUT_PATH, features.shape)
    print('columns:', features.columns)
    print('nulls per column:')
    for c in features.columns:
        n = features[c].null_count()
        if n:
            print(f'  {c}: {n}')
    print('gender values:', features['gender'].value_counts().to_dicts())
    print('treatment / target balance:')
    print(features.select(['treatment', 'target']).mean())


if __name__ == '__main__':
    main()
