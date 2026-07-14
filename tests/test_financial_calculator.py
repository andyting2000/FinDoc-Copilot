from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.schemas.calculator import CalculatorRequest
from app.services.auth_service import register_user
from app.services.financial_calculator import CalculatorError, calculate


def test_decimal_addition_has_no_float_precision_leakage():
    result = calculate("add", [Decimal("0.1"), Decimal("0.2")])

    assert result == Decimal("0.30")
    assert str(result) == "0.30"


def test_calculator_rejects_binary_float_operands():
    with pytest.raises(ValidationError):
        CalculatorRequest(operation="add", operands=[0.1, "0.2"])

    with pytest.raises(CalculatorError):
        calculate("add", [Decimal("0.2"), 0.1])


@pytest.mark.parametrize(
    ("operation", "operands", "expected"),
    [
        ("add", [Decimal("10.005"), Decimal("0")], Decimal("10.01")),
        ("subtract", [Decimal("10.00"), Decimal("2.345")], Decimal("7.66")),
        ("multiply", [Decimal("3.335"), Decimal("2")], Decimal("6.67")),
        ("divide", [Decimal("10"), Decimal("4")], Decimal("2.50")),
        ("percentage", [Decimal("1"), Decimal("3")], Decimal("33.3333")),
        ("percentage_change", [Decimal("100"), Decimal("112.34567")], Decimal("12.3457")),
    ],
)
def test_supported_operations_and_rounding(operation, operands, expected):
    assert calculate(operation, operands) == expected


def test_divide_by_zero_fails_clearly():
    with pytest.raises(CalculatorError, match="Cannot divide by zero"):
        calculate("divide", [Decimal("10"), Decimal("0")])


def test_calculator_api_contract(monkeypatch):
    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "calculator-user", "password")
        response = client.post(
            "/api/calculator/calculate",
            headers=headers,
            json={"operation": "percentage_change", "operands": ["100", "110"]},
        )

    assert response.status_code == 200
    assert response.json() == {
        "operation": "percentage_change",
        "result": "10.0000",
        "rounding": "ROUND_HALF_UP; money=0.01; percentage=0.0001",
    }


def test_calculator_api_rejects_float_json_operand(monkeypatch):
    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "calculator-float-user", "password")
        response = client.post(
            "/api/calculator/calculate",
            headers=headers,
            json={"operation": "add", "operands": [0.1, "0.2"]},
        )

    assert response.status_code == 422
    assert "binary floats" in response.text


def login_headers(client: TestClient, monkeypatch, username: str, password: str):
    _ = monkeypatch
    email = f"{username}@example.com"
    try:
        register_user(email, password)
    except Exception:
        pass

    login_response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    token = login_response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
