from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..auth.roles import Permission, require_permission
from ..db.engine import Database
from ..db.models import MovementType, User
from ..db.repositories import MovementRepository, ProductRepository
from ..domain.inventory import plan_sale


@dataclass(frozen=True)
class SaleResult:
    product_id: str
    product_name: str
    quantity: int
    unit_price: float
    total_value: float
    quantity_before: int
    quantity_after: int
    movement_id: int

    @property
    def message(self) -> str:
        return (
            f"Sale recorded: {self.quantity} x {self.product_name} at {self.unit_price:.2f} each. "
            f"Total: {self.total_value:.2f}. Stock is now {self.quantity_after} unit(s)."
        )


def record_sale(
    database: Database,
    actor: User,
    product_id: str,
    quantity: int,
    unit_price: float,
    sale_date: date | str | None = None,
) -> SaleResult:
    require_permission(actor, Permission.BILL_SALE)
    plan = plan_sale(quantity, unit_price)

    with database.transaction() as connection:
        products = ProductRepository(connection)
        movements = MovementRepository(connection)
        product = products.require(product_id)
        change = products.adjust_quantity(product_id, plan.delta)
        movement_id = movements.record(
            product_id=product_id,
            movement_type=MovementType.SALE,
            quantity_change=plan.delta,
            quantity_before=change.quantity_before,
            quantity_after=change.quantity_after,
            product_name=product.product_name,
            category_name=product.category_name,
            unit_price=plan.unit_price,
            total_value=plan.total_value,
            event_date=sale_date,
            actor_user_id=actor.id,
            actor_username=actor.username,
        )

    return SaleResult(
        product_id=product_id,
        product_name=product.product_name,
        quantity=int(quantity),
        unit_price=plan.unit_price,
        total_value=plan.total_value,
        quantity_before=change.quantity_before,
        quantity_after=change.quantity_after,
        movement_id=movement_id,
    )
