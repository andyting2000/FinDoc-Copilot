from decimal import Decimal, ROUND_HALF_UP

from app.schemas.calculator import CalculatorOperation


MONEY_QUANT = Decimal("0.01")
PERCENT_QUANT = Decimal("0.0001")
ROUNDING_POLICY = "ROUND_HALF_UP; money=0.01; percentage=0.0001"


class CalculatorError(ValueError):
    pass


def calculate(operation: CalculatorOperation, operands: list[Decimal]) -> Decimal:
    _ensure_decimal_operands(operands)

    if operation == "add":
        _require_min_operands(operands, 2, operation)
        return _quantize_money(sum(operands, Decimal("0")))

    if operation == "subtract":
        _require_min_operands(operands, 2, operation)
        result = operands[0]
        for operand in operands[1:]:
            result -= operand
        return _quantize_money(result)

    if operation == "multiply":
        _require_min_operands(operands, 2, operation)
        result = Decimal("1")
        for operand in operands:
            result *= operand
        return _quantize_money(result)

    if operation == "divide":
        _require_exact_operands(operands, 2, operation)
        if operands[1] == Decimal("0"):
            raise CalculatorError("Cannot divide by zero.")
        return _quantize_money(operands[0] / operands[1])

    if operation == "percentage":
        _require_exact_operands(operands, 2, operation)
        if operands[1] == Decimal("0"):
            raise CalculatorError("Cannot calculate percentage with a zero total.")
        return _quantize_percent((operands[0] / operands[1]) * Decimal("100"))

    if operation == "percentage_change":
        _require_exact_operands(operands, 2, operation)
        if operands[0] == Decimal("0"):
            raise CalculatorError("Cannot calculate percentage change from zero.")
        return _quantize_percent(((operands[1] - operands[0]) / operands[0]) * Decimal("100"))

    raise CalculatorError(f"Unsupported calculator operation: {operation}.")


def _ensure_decimal_operands(operands: list[Decimal]) -> None:
    if any(not isinstance(operand, Decimal) for operand in operands):
        raise CalculatorError("Calculator operands must be Decimal values.")


def _require_min_operands(
    operands: list[Decimal],
    minimum: int,
    operation: CalculatorOperation,
) -> None:
    if len(operands) < minimum:
        raise CalculatorError(f"{operation} requires at least {minimum} operands.")


def _require_exact_operands(
    operands: list[Decimal],
    expected: int,
    operation: CalculatorOperation,
) -> None:
    if len(operands) != expected:
        raise CalculatorError(f"{operation} requires exactly {expected} operands.")


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _quantize_percent(value: Decimal) -> Decimal:
    return value.quantize(PERCENT_QUANT, rounding=ROUND_HALF_UP)
