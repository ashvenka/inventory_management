from __future__ import annotations

from datetime import date

from conftest import quantity_of
from inventory_management.db.repositories import MovementRepository
from inventory_management.services.reconcile import is_consistent, reconcile_stock
from inventory_management.services.restock import record_restock
from inventory_management.services.sales import record_sale
from inventory_management.services.writeoff import write_off_expired


def test_the_ledger_sums_to_the_opening_balance_of_every_product(database, catalogue):
    with database.connection() as connection:
        derived = MovementRepository(connection).derived_quantities()

    assert derived["P1"] == 100
    assert derived["P4"] == 0
    assert reconcile_stock(database) == []


def test_a_mixed_sequence_of_movements_stays_reconciled(database, cashier, manager, catalogue):
    record_sale(database, cashier, "P1", 5, 10.0)
    record_restock(database, manager, ["P1", "P2"], 25)
    record_sale(database, cashier, "P2", 10, 25.5)
    write_off_expired(database, manager, date.today())

    assert quantity_of(database, "P1") == 120
    assert quantity_of(database, "P2") == 55
    assert quantity_of(database, "P3") == 0
    assert is_consistent(database)


def test_a_direct_quantity_edit_is_reported_as_a_discrepancy(database, catalogue):
    with database.transaction() as connection:
        connection.execute("UPDATE products SET quantity = quantity - 10 WHERE product_id = 'P1'")

    discrepancies = reconcile_stock(database)

    assert [item.product_id for item in discrepancies] == ["P1"]
    assert discrepancies[0].projected_quantity == 90
    assert discrepancies[0].derived_quantity == 100
    assert discrepancies[0].difference == -10
