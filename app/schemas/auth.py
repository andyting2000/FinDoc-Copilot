from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128


def normalize_email_value(value: str) -> str:
    return value.strip().lower()


def validate_email_like(value: str) -> str:
    normalized = normalize_email_value(value)
    if not normalized:
        raise ValueError("Email is required.")
    if " " in normalized:
        raise ValueError("Email must not contain spaces.")
    if normalized.count("@") != 1:
        raise ValueError('Email must contain one "@".')
    local_part, domain_part = normalized.split("@", 1)
    if not local_part:
        raise ValueError("Email local part is required.")
    if not domain_part:
        raise ValueError("Email domain is required.")
    if "." not in domain_part:
        raise ValueError('Email domain must contain ".".')
    return normalized


def validate_password_strength(value: str) -> str:
    if not any(character.isalpha() for character in value):
        raise ValueError("Password must include at least one letter.")
    if not any(character.isdigit() for character in value):
        raise ValueError("Password must include at least one number.")
    return value


class LoginRequest(BaseModel):
    email: str
    password: str

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_username_field(cls, data):
        if isinstance(data, dict) and "email" not in data and "username" in data:
            return {**data, "email": data["username"]}
        return data

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return validate_email_like(value)


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str = Field(..., min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)
    confirm_password: str = Field(
        ...,
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
    )

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return validate_email_like(value)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        return validate_password_strength(value)

    @model_validator(mode="after")
    def validate_passwords_match(self):
        if self.password != self.confirm_password:
            raise ValueError("Password and confirmation must match.")
        return self


class UserIdentity(BaseModel):
    user_id: str
    email: str
    is_admin: bool = False
    account_type: Literal["admin", "user"] = "user"

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_username_field(cls, data):
        if isinstance(data, dict) and "email" not in data and "username" in data:
            return {**data, "email": data["username"]}
        return data


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserIdentity


class AuthStatus(BaseModel):
    authenticated: bool
    user: UserIdentity


class RegisterResponse(BaseModel):
    message: str
    user: UserIdentity


class DeleteAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_phrase: str
    current_password: str = Field(min_length=1)

    @field_validator("current_password")
    @classmethod
    def password_cannot_be_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("Current password is required.")
        return value


class DeleteAccountResponse(BaseModel):
    message: str
    deleted_user_id: str


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1)
    new_password: str = Field(..., min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)
    confirm_new_password: str = Field(
        ...,
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
    )

    @field_validator("current_password")
    @classmethod
    def current_password_cannot_be_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("Current password is required.")
        return value

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, value: str) -> str:
        return validate_password_strength(value)

    @model_validator(mode="after")
    def validate_new_passwords_match(self):
        if self.new_password != self.confirm_new_password:
            raise ValueError("New password and confirmation must match.")
        return self


class ChangePasswordResponse(BaseModel):
    message: str


class LogoutResponse(BaseModel):
    message: str
