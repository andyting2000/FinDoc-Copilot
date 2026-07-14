import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.auth_service import create_password_hash


def generate_env_line(password: str) -> str:
    return f"AUTH_ADMIN_PASSWORD_HASH={create_password_hash(password)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an AUTH_ADMIN_PASSWORD_HASH value."
    )
    parser.add_argument("password", help="Real admin login password to hash.")
    args = parser.parse_args()
    print(generate_env_line(args.password))


if __name__ == "__main__":
    main()
