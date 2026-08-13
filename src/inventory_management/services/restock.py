from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..auth.roles import Permission, require_permission
from ..clock import today
from ..db.engine import Database
from ..db.models import MovementType, User
from ..db.repositories import MovementRepository, ProductRepository
from ..domain.inventory import plan_restock
from ..errors import NotFoundError, ValidationError


@dataclass(frozen=True)
class RestockLine:
    product_id: str
    product_name: str
    quantity_before: int
    quantity_after: int
    movement_id: int


@dataclass(frozen=True)
class RestockResult:
    quantity_added: int
    lines: list[RestockLine] = field(default_factory=list)

    @property
    def updated_count(self) -> int:
        return len(self.lines)

    @property
    def message(self) -> str:
        return f"Added {self.quantity_added} unit(s) to {self.updated_count} product(s)."


def record_restock(
    database: Database,
    actor: User,
    product_ids: Sequence[str],
    quantity_to_add: int,
) -> RestockResult:
    require_permission(actor, Permission.RESTOCK)
    if not product_ids:
        raise ValidationError("Select at least one product to restock.")
    if int(quantity_to_add) < 1:
        raise ValidationError("Restock quantity must be at least 1 unit.")

    event_date = str(today())
    lines: list[RestockLine] = []

    with database.transaction() as connection:
        products = ProductRepository(connection)
        movements = MovementRepository(connection)
        for product_id in product_ids:
            product = products.get(product_id)
            if product is None:
                continue
            plan = plan_restock(quantity_to_add, product.product_price)
            change = products.adjust_quantity(product_id, plan.delta)
            movement_id = movements.record(
                product_id=product_id,
                movement_type=MovementType.RESTOCK,
                quantity_change=plan.delta,
                quantity_before=change.quantity_before,
                quantity_after=change.quantity_after,
                product_name=product.product_name,
                category_name=product.category_name,
                unit_price=plan.unit_price,
                total_value=plan.total_value,
                event_date=event_date,
                actor_user_id=actor.id,
                actor_username=actor.username,
            )
            lines.append(
                RestockLine(
                    product_id=product_id,
                    product_name=product.product_name,
                    quantity_before=change.quantity_before,
                    quantity_after=change.quantity_after,
                    movement_id=movement_id,
                )
            )
        if not lines:
            raise NotFoundError("None of the selected products were found in the catalogue.")

    return RestockResult(quantity_added=int(quantity_to_add), lines=lines)
