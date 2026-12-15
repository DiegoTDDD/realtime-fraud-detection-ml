# Spec 003: static type checking in CI

## Problem
CI ran lint and tests but no type checker, so a wrong argument type or an unchecked None reached
review only by reading.

## Requirement
mypy runs in CI on the dashboard, scoring, scripts and training modules with `check_untyped_defs`, and the build fails on any error.
