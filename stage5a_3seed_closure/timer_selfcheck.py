"""Run the approved CPU self-check while writing only to this workspace."""

from pathlib import Path
from types import FunctionType
from template_timer import self_check

target=Path(__file__).resolve().parent/"template_timer_selfcheck.jsonl"
check=FunctionType(self_check.__code__,{**self_check.__globals__,"SELF_CHECK":target},self_check.__name__)
check()
