def format_hf_error(exc: Exception) -> str:
    parts = [f"{type(exc).__name__}: {str(exc).strip()}"]
    response = getattr(exc, "response", None)

    if response is not None:
        status_code = getattr(response, "status_code", None)
        if status_code is not None:
            parts.append(f"status={status_code}")

        body = getattr(response, "text", "")
        if body:
            parts.append(f"body={body[:1200]}")

    return " | ".join(parts)
