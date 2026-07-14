import logging

from fastapi import APIRouter, Depends, HTTPException

from app.schemas.calculator import CalculatorRequest, CalculatorResponse
from app.services.auth_service import AuthContext, require_normal_user
from app.services.financial_calculator import (
    ROUNDING_POLICY,
    CalculatorError,
    calculate,
)
from app.services.observability import log_event

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/calculate", response_model=CalculatorResponse)
def calculate_financial_value(
    request: CalculatorRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    try:
        result = calculate(request.operation, request.operands)
    except CalculatorError as exc:
        log_event(
            logger,
            "calculator.failed",
            logging.WARNING,
            user_id=auth.user.user_id,
            operation=request.operation,
            reason=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(
        logger,
        "calculator.succeeded",
        user_id=auth.user.user_id,
        operation=request.operation,
    )
    return CalculatorResponse(
        operation=request.operation,
        result=result,
        rounding=ROUNDING_POLICY,
    )
