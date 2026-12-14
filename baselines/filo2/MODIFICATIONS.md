# Modifications to FILO2

This directory is a copy of [FILO2](https://github.com/acco93/filo2) by Luca Accorsi and
Daniele Vigo, licensed under GPL-3.0 (see `LICENSE` in this directory). It is used only as
the comparison baseline for the solver in this repository.

Changes from upstream:

- **2 June 2026, `instance/Parser.cpp`** (Janay Bhanushali): demands are read as floating
  point and converted to `int`, so instance files that write demands as decimals parse
  instead of failing.

The `build_wsl_tl/` directory holds a build of this modified source.
