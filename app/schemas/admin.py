from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.auth import (
    PASSWORD_MAX_LENGTH,
    PASSWORD_MIN_LENGTH,
    validate_email_like,
    validate_password_strength,
)


class AdminUserSummary(BaseModel):
    user_id: str
    email: str
    is_admin: bool = False
    account_type: str = "user"
    created_at: str | None = None
    uploaded_pdf_count: int | None = Field(default=None, ge=0)
    chat_session_count: int | None = Field(default=None, ge=0)
    can_delete: bool = True
    can_reset_password: bool = True


class AdminUserListResponse(BaseModel):
    users: list[AdminUserSummary]


class AdminCreateUserRequest(BaseModel):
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


class AdminResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_password: str = Field(..., min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)
    confirm_password: str = Field(
        ...,
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
    )

    @field_validator("new_password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        return validate_password_strength(value)

    @model_validator(mode="after")
    def validate_passwords_match(self):
        if self.new_password != self.confirm_password:
            raise ValueError("Password and confirmation must match.")
        return self


class AdminMutationResponse(BaseModel):
    message: str
    user_id: str | None = None
