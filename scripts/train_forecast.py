from __future__ import annotations

import argparse
from dataclasses import replace

from inventory_management.config import get_settings
from inventory_management.db.engine import Database
from inventory_management.db.migrations import upgrade
from inventory_management.db.repositories import UserRepository
from inventory_management.errors import InventoryError
from inventory_management.services.catalog import load_sales_history
from inventory_management.services.forecasting import train_and_register, trainable_series


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and register demand-forecast models outside the dashboard."
    )
    parser.add_argument(
        "--as-user", required=True, help="Username recorded as the actor on the model version."
    )
    parser.add_argument("--category", default=None, help="Restrict training to one category.")
    parser.add_argument("--product", default=None, help="Train this product only.")
    parser.add_argument(
        "--all-products", action="store_true", help="Train every product that has sales history."
    )
    parser.add_argument("--horizon", type=int, default=None, help="Months to forecast ahead.")
    parser.add_argument("--folds", type=int, default=None, help="Rolling-origin backtest folds.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the training epochs.")
    return parser


def select_series(sales, category: str | None, product: str | None) -> list[tuple[str, str]]:
    series = trainable_series(sales)
    if category:
        series = [pair for pair in series if pair[0] == category]
    if product:
        series = [pair for pair in series if pair[1] == product]
    return series


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.product and not args.all_products:
        raise SystemExit("Pass --product NAME or --all-products.")

    settings = get_settings()
    forecast_settings = settings.forecast
    if args.folds is not None:
        forecast_settings = replace(forecast_settings, backtest_folds=args.folds)
    if args.epochs is not None:
        forecast_settings = replace(forecast_settings, epochs=args.epochs)

    database = Database.from_settings(settings)
    upgrade(database)

    with database.connection() as connection:
        actor = UserRepository(connection).require_by_username(args.as_user)

    sales = load_sales_history(database)
    series = select_series(sales, args.category, args.product)
    if not series:
        raise SystemExit("No sales history matches that selection.")

    failures = 0
    for category, product_name in series:
        try:
            report = train_and_register(
                database,
                actor,
                category,
                product_name,
                settings=forecast_settings,
                horizon=args.horizon,
                sales=sales,
            )
        except InventoryError as error:
            failures += 1
            print(f"{category}/{product_name}  skipped: {error}")
            continue
        print(report.summary)

    print(f"trained {len(series) - failures} of {len(series)} series")
    return 1 if failures and failures == len(series) else 0


if __name__ == "__main__":
    raise SystemExit(main())
