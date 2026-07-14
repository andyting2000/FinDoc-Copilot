from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator


CalculatorOperation = Literal[
    "add",
    "subtract",
    "multiply",
    "divide",
    "percentage",
    "percentage_change",
]


class CalculatorRequest(BaseModel):
    operation: CalculatorOperation
    operands: list[Decimal] = Field(min_length=1, max_length=20)

    @field_validator("operands", mode="before")
    @classmethod
    def parse_operands(cls, value):
        if not isinstance(value, list):
            raise ValueError("Calculator operands must be a list.")
        return [_parse_decimal_operand(item) for item in value]

    @model_validator(mode="after")
    def validate_operand_count(self):
        if self.operation in {"add", "subtract", "multiply"} and len(self.operands) < 2:
            raise ValueError(f"{self.operation} requires at least 2 operands.")
        if self.operation in {"divide", "percentage", "percentage_change"} and len(self.operands) != 2:
            raise ValueError(f"{self.operation} requires exactly 2 operands.")
        return self


class CalculatorResponse(BaseModel):
    operation: CalculatorOperation
    result: Decimal
    rounding: str

    @field_serializer("result")
    def serialize_decimal_result(self, value: Decimal) -> str:
        return format(value, "f")


def _parse_decimal_operand(value) -> Decimal:
    if isinstance(value, float):
        raise ValueError("Calculator operands must not use binary floats.")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        normalized = value.strip().replace(",", "")
        if normalized.startswith("(") and normalized.endswith(")"):
            normalized = f"-{normalized[1:-1]}"
        for symbol in ["$"]:
            normalized = normalized.replace(symbol, "")
        try:
            return Decimal(normalized)
        except InvalidOperation as exc:
            raise ValueError("Calculator operand must be Decimal-compatible.") from exc
    raise ValueError("Calculator operand must be Decimal-compatible.")
