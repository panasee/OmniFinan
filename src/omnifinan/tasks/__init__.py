"""Declarative, offline-validatable research plans and evidence reports."""

from .report import render_html
from .runner import TaskError, TaskResult, run, validate
from .spec import schema

__all__ = ["TaskError", "TaskResult", "render_html", "run", "schema", "validate"]
