# autoshift_edge_diagnostics

Standalone live-AUG edge autoshift viewer extracted into its own mini-project.

## Features

- single-window autoshift viewer for VTA, ECE, and LIN
- `--mm` radial-shift mode using raw equilibrium mapping
- `--fullshot` shift-versus-time summaries with PNG/CSV output
- `--good-ranges` and `--good-ranges-file` filtering for fullshot runs
- local ELM masking and `ida.inp` parsing helpers

## Usage

Run from this folder with the local package on the path:

```bash
PYTHONPATH=src python -m autoshift_edge_diagnostics --help
PYTHONPATH=src python -m autoshift_edge_diagnostics --shot 37737 --trange 2,3 --mean --autoshift
PYTHONPATH=src python -m autoshift_edge_diagnostics --shot 37737 --fullshot 0.2 0.05 --mean --autoshift --mm --print
```

To override the AUG shotfile root, set:

```bash
export AUTOSHIFT_EDGE_DIAGNOSTICS_SHOTFILE_BASE=/shares/experiments/aug-shotfiles
```
