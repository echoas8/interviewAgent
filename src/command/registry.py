from __future__ import annotations

from command.handlers.export import export_command
from command.handlers.exit import exit_command
from command.handlers.help import help_command
from command.handlers.history import history_command
from command.handlers.mock import mock_command
from command.handlers.resume import resume_command
from command.handlers.skip import skip_command
from command.handlers.status import status_command
from command.parser import CommandParser


def create_command_parser() -> CommandParser:
    parser = CommandParser()
    for command in (
        status_command,
        skip_command,
        resume_command,
        history_command,
        mock_command,
        export_command,
        help_command,
        exit_command,
    ):
        parser.register(command)

    return parser
