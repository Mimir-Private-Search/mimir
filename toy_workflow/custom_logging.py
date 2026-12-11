import logging


class PartyColorFormatter(logging.Formatter):
    RESET = "\x1b[0m"

    COLORS = {
        "INFO": "\x1b[37;20m",  # white
        "CLIENT": "\x1b[33;20m",  # orange
        "CLIENT_CRYPTO": "\x1b[38;5;214m",  # darker orange
        "CLIENT_COST": "\x1b[38;5;208m",  # yellow
        "SERVER": "\x1b[38;5;81m",  # blue
        "SERVER_COST": "\x1b[34;20m",  # green
        "ERROR": "\x1b[31;20m",  # red
    }

    BASE_FORMAT = (
        # "%(asctime)s - %(party)s - %(levelname)s - %(message)s "
        "%(party)s  - %(message)s "
        "(%(filename)s:%(lineno)d)"
    )

    def format(self, record):
        party = getattr(record, "party", "INFO")

        # Errors and warnings always red
        if record.levelno >= logging.ERROR:
            color = self.COLORS["ERROR"]
        else:
            color = self.COLORS.get(party, self.COLORS["INFO"])

        formatter = logging.Formatter(color + self.BASE_FORMAT + self.RESET)
        return formatter.format(record)


class PartyLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        kwargs.setdefault("extra", {})
        kwargs["extra"]["party"] = self.extra["party"]
        return msg, kwargs


base_logger = logging.getLogger("Mimir")
base_logger.setLevel(logging.DEBUG)

handler = logging.StreamHandler()
handler.setLevel(logging.DEBUG)
handler.setFormatter(PartyColorFormatter())

base_logger.addHandler(handler)

log_info = PartyLogger(base_logger, {"party": "INFO"})
log_client = PartyLogger(base_logger, {"party": "CLIENT"})
log_client_cost = PartyLogger(base_logger, {"party": "CLIENT_COST"})
log_client_crypto = PartyLogger(base_logger, {"party": "CLIENT_CRYPTO"})
log_server = PartyLogger(base_logger, {"party": "SERVER"})
log_server_cost = PartyLogger(base_logger, {"party": "SERVER_COST"})
