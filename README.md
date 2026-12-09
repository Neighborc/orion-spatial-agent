# orion-spatial-agent

**Can an LLM agent be trusted to run a spatial tissue analysis?** This project gives an agent a spatial single-cell analysis pipeline for multiplex tissue imaging, exposed as MCP tools, and then measures its answers: correctness against a deterministic reference pipeline, run-to-run variance, and how often it states numbers no tool produced.

Data: [Orion-CRC](https://zenodo.org/records/7637988) (Lin et al., *Nature Cancer* 2023): same-section H&E + 19-plex immunofluorescence in colorectal cancer.

> 🚧 Work in progress. See [DESIGN.md](DESIGN.md) for the plan and evaluation design.

## Quickstart (data)
```bash
scripts/download_tables.sh CRC01 CRC02 CRC03   # ~2.4 GB, anonymous S3, needs the aws CLI
```

## License
Code: MIT. Data: see the Orion-CRC record for its licence and citation.
