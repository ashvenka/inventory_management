from __future__ import annotations

from dataclasses import dataclass

from ..db.engine import Database
from ..db.repositories import MovementRepository, ProductRepository


@dataclass(frozen=True)
class Discrepancy:
    product_id: str
    projected_quantity: int
    derived_quantity: int

    @property
    def difference(self) -> int:
        return self.projected_quantity - self.derived_quantity


def reconcile_stock(database: Database) -> list[Discrepancy]:
    with database.connection() as connection:
        products = {
            product.product_id: product.quantity
            for product in ProductRepository(connection).list_all()
        }
        derived = MovementRepository(connection).derived_quantities()
    return [
        Discrepancy(
            product_id=product_id,
            projected_quantity=quantity,
            derived_quantity=derived.get(product_id, 0),
        )
        for product_id, quantity in sorted(products.items())
        if quantity != derived.get(product_id, 0)
    ]


def is_consistent(database: Database) -> bool:
    return not reconcile_stock(database)
