import logging
import sys


CONSOLE_HANDLER_NAME = "findoc_console"


def configure_application_logging(level_name: str) -> int:
    level = logging._nameToLevel.get(str(level_name).upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    handler = next(
        (
            candidate
            for candidate in root_logger.handlers
            if getattr(candidate, "name", "") == CONSOLE_HANDLER_NAME
        ),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.name = CONSOLE_HANDLER_NAME
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        root_logger.addHandler(handler)
    handler.setLevel(level)
    return level
