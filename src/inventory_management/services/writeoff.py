from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from ..auth.roles import Permission, require_permission
from ..clock import today
from ..db.engine import Database
from ..db.models import MovementType, User
from ..db.repositories import MovementRepository, ProductRepository
from ..domain.inventory import plan_write_off


@dataclass(frozen=True)
class WriteOffLine:
    product_id: str
    product_name: str
    quantity_written_off: int
    value_written_off: float
    movement_id: int


@dataclass(frozen=True)
class WriteOffResult:
    lines: list[WriteOffLine] = field(default_factory=list)

    @property
    def product_count(self) -> int:
        return len(self.lines)

    @property
    def total_units(self) -> int:
        return sum(line.quantity_written_off for line in self.lines)

    @property
    def total_value(self) -> float:
        return float(sum(line.value_written_off for line in self.lines))

    @property
    def message(self) -> str:
        if not self.lines:
            return "No expired stock to write off."
        return (
            f"Wrote off {self.total_units} unit(s) across {self.product_count} product(s) "
            f"({self.total_value:,.2f} of expired value)."
        )


def write_off_expired(
    database: Database,
    actor: User,
    as_of: date | str | None = None,
    product_ids: Sequence[str] | None = None,
) -> WriteOffResult:
    require_permission(actor, Permission.WRITE_OFF)
    cutoff = str(as_of or today())
    selected = None if product_ids is None else set(product_ids)
    event_date = str(today())
    lines: list[WriteOffLine] = []

    with database.transaction() as connection:
        products = ProductRepository(connection)
        movements = MovementRepository(connection)
        for product in products.list_expired(cutoff):
            if selected is not None and product.product_id not in selected:
                continue
            plan = plan_write_off(product.quantity, product.product_price)
            change = products.adjust_quantity(product.product_id, plan.delta)
            movement_id = movements.record(
                product_id=product.product_id,
                movement_type=MovementType.WRITE_OFF,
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
                WriteOffLine(
                    product_id=product.product_id,
                    product_name=product.product_name,
                    quantity_written_off=abs(plan.delta),
                    value_written_off=plan.total_value,
                    movement_id=movement_id,
                )
            )

    return WriteOffResult(lines=lines)
