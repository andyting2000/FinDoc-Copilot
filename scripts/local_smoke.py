import json
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.main import app


def run_smoke() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    with TestClient(app) as client:
        health = client.get("/health")
        _record(checks, "health", health.status_code == 200, health.status_code)
        database_ready = (
            health.status_code == 200
            and health.json().get("database", {}).get("ready") is True
        )

        admin_login = client.post(
            "/api/auth/login",
            json={
                "email": settings.AUTH_ADMIN_EMAIL,
                "password": settings.AUTH_ADMIN_PASSWORD,
            },
        )
        admin_token = (
            admin_login.json().get("access_token")
            if admin_login.status_code == 200
            else ""
        )
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        smoke_email = f"local-smoke-{uuid.uuid4().hex[:8]}@app.my"
        smoke_password = "SmokePass123"
        create_user = client.post(
            "/api/admin/users",
            headers=admin_headers,
            json={
                "email": smoke_email,
                "password": smoke_password,
                "confirm_password": smoke_password,
            },
        )
        _record(
            checks,
            "admin_create_smoke_user",
            create_user.status_code == 201,
            create_user.status_code,
        )

        login = client.post(
            "/api/auth/login",
            json={
                "email": smoke_email,
                "password": smoke_password,
            },
        )
        _record(checks, "auth_login", login.status_code == 200, login.status_code)
        token = login.json().get("access_token") if login.status_code == 200 else ""
        headers = {"Authorization": f"Bearer {token}"}

        me = client.get("/api/auth/me", headers=headers)
        _record(checks, "auth_me", me.status_code == 200, me.status_code)

        calculator = client.post(
            "/api/calculator/calculate",
            headers=headers,
            json={"operation": "add", "operands": ["0.10", "0.20"]},
        )
        _record(
            checks,
            "calculator_decimal_add",
            calculator.status_code == 200 and calculator.json().get("result") == "0.30",
            calculator.status_code,
        )

        sessions = client.get("/api/chat/sessions", headers=headers)
        _record(checks, "chat_sessions_list", sessions.status_code == 200, sessions.status_code)

        if database_ready:
            pdfs = client.get("/api/pdfs", headers=headers)
            _record(checks, "pdfs_list", pdfs.status_code == 200, pdfs.status_code)
        else:
            checks.append({
                "name": "pdfs_list",
                "passed": True,
                "status_code": None,
                "skipped": "database_not_ready",
            })

    failed = [check for check in checks if not check["passed"]]
    return {
        "passed": len(failed) == 0,
        "checks": checks,
    }


def _record(checks: list[dict[str, Any]], name: str, passed: bool, status_code: int) -> None:
    checks.append({"name": name, "passed": passed, "status_code": status_code})


def main() -> int:
    report = run_smoke()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
