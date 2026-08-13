from __future__ import annotations

import threading

from conftest import movement_count, quantity_of
from inventory_management.db.engine import write_transaction
from inventory_management.db.repositories import ProductRepository
from inventory_management.errors import InsufficientStockError, InventoryError
from inventory_management.services.sales import record_sale


def run_concurrently(targets):
    barrier = threading.Barrier(len(targets))
    outcomes: list[object] = []
    lock = threading.Lock()

    def wrapper(target):
        def runner():
            barrier.wait()
            try:
                result = target()
            except InventoryError as error:
                result = error
            with lock:
                outcomes.append(result)

        return runner

    threads = [threading.Thread(target=wrapper(target)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    for thread in threads:
        assert not thread.is_alive(), "a concurrent stock operation deadlocked"
    return outcomes


def test_two_concurrent_sales_both_reduce_the_stock(database, cashier, catalogue):
    outcomes = run_concurrently(
        [
            lambda: record_sale(database, cashier, "P1", 30, 10.0),
            lambda: record_sale(database, cashier, "P1", 20, 10.0),
        ]
    )

    assert all(not isinstance(outcome, InventoryError) for outcome in outcomes), outcomes
    assert quantity_of(database, "P1") == 50
    assert movement_count(database) == 5


def test_concurrent_sales_that_exceed_stock_cannot_both_succeed(database, cashier, catalogue):
    outcomes = run_concurrently(
        [
            lambda: record_sale(database, cashier, "P2", 30, 25.5),
            lambda: record_sale(database, cashier, "P2", 30, 25.5),
        ]
    )

    failures = [outcome for outcome in outcomes if isinstance(outcome, InventoryError)]
    assert len(failures) == 1
    assert isinstance(failures[0], InsufficientStockError)
    assert quantity_of(database, "P2") == 10
    assert movement_count(database) == 4


def test_a_stale_read_cannot_overwrite_a_committed_change(database, catalogue):
    with database.connection() as first, database.connection() as second:
        stale = ProductRepository(first).require("P1")

        with write_transaction(second):
            ProductRepository(second).adjust_quantity("P1", -30)

        with write_transaction(first):
            change = ProductRepository(first).adjust_quantity("P1", -20)

    assert stale.quantity == 100
    assert change.quantity_before == 70
    assert change.quantity_after == 50
    assert quantity_of(database, "P1") == 50


def test_many_concurrent_sales_of_one_unit_each_are_all_recorded(database, cashier, catalogue):
    outcomes = run_concurrently([lambda: record_sale(database, cashier, "P1", 1, 10.0)] * 8)

    assert all(not isinstance(outcome, InventoryError) for outcome in outcomes), outcomes
    assert quantity_of(database, "P1") == 92
    assert movement_count(database) == 11
