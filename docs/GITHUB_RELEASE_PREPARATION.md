# GitHub release preparation

This checklist records the local preparation completed for a public repository. No Git repository was initialized, no remote was added, and no commit or publication was made.

## Repository state

- The workspace has no root `.git` directory, so a root Git status and remote could not be reported. `sionna/` is a large nested third-party checkout and is excluded from the SONA repository.
- `pyproject.toml` defines the installable `nvidia-sona` package and `sona` CLI. `requirements.txt` provides runtime and research dependencies, including `sionna==2.2.1`.
- Windows installation, dashboard launch, CLI examples, and the verified full test command are documented in the root README and installation guide.
- The full test command was rerun on 2026-12-12 and completed with 78 passing tests in 77.95 seconds. Local installation, CLI execution, and dashboard health were also validated in the completed integration pass.

## Security and privacy scan

- Scanned project source, documentation, configuration, and generated output text for common credential assignments, token patterns, private keys, and credential-bearing URLs. No likely secret values were found.
- Found machine-specific absolute paths only in generated output JSON/manifests. The root `.gitignore` excludes those raw generated files; the curated public tables are made from an explicit aggregate-column allowlist and the preparation script rejects Windows absolute paths.
- `.venv/`, bytecode/caches, editor state, temporary files, the local vendor checkout, and local agent integration state are excluded.
- Existing research outputs are not deleted. Experiment 25 and Experiment 35 model bundles remain included by the output ignore exceptions. Only the curated `outputs/sona/public_release/` snapshot is included from the broader generated SONA output tree.

## Large files

The validated Experiment 25 bundle is 92.4 MB and is configured for Git LFS in `.gitattributes`. Confirm that the selected GitHub plan has sufficient LFS storage and bandwidth before pushing it. The Experiment 35 bundle is 36.8 MB and is retained as a regular file.

Other existing large generated files are ignored, not removed: Experiment 26 model bundle (129.0 MB), Experiment 34 bundle (99.0 MB), Experiment 32 model bundle (36.8 MB), the legacy BER model (78.4 MB), and the multi-user resource-decision CSV (39.9 MB). The local `.venv/` is approximately 3.35 GB and the third-party `sionna/` checkout approximately 869 MB; neither belongs in this repository.

## Suggested GitHub metadata

**Description**

> AI-native wireless research prototype integrating OFDM simulation, machine-learning-based reliability prediction, intelligent RAN control, mobility, MIMO beamforming and multi-user OFDMA.

**Topics**

`wireless-communications` · `6g` · `ran` · `ofdm` · `mimo` · `beamforming` · `machine-learning` · `sionna` · `streamlit`

## Remaining publication steps

- [ ] Choose and add a root `LICENSE`. No license is present; the project should not imply an open-source reuse grant until its owner selects one.
- [ ] Initialize or connect the intended root Git repository and review the initial staged file list, including the two model bundles and curated report snapshot.
- [ ] Install Git LFS for the publishing identity, confirm the Experiment 25 pointer and upload capacity, then verify a clean clone downloads both required model files.
- [ ] Set the repository description and topics above, verify links and figures in GitHub's rendered README, and select public visibility manually.
- [ ] Create a versioned release only after the clean-clone installation and full test command pass on the target release environment.

## Curated public research artifacts

Run this command to regenerate only the selected aggregate CSVs and figures from their existing local reports:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_public_release_artifacts.py
```

The utility preserves source outputs and writes a provenance manifest under `outputs/sona/public_release/`. It does not rerun simulations or generate research results.
