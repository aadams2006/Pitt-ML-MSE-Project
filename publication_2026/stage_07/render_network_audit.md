# Offline renderer audit

Automatic review rejected polling the first PDF rendering process because it observed an unexpected external Visual Studio telemetry endpoint. The manuscript generator itself contains no HTTP client, socket call, subprocess, browser launch or remote image: DOI URLs are printed as reference text; figures are local file reads.

The renderer was further isolated by removing its import of publication_2026.common, which unnecessarily imported the training stack and legacy project modules. ROOT, JSON writing and SHA-256 are now defined locally using the standard library. Matplotlib uses the noninteractive Agg backend and local installed fonts; no remote resources are loaded by this script. This change reduces the dependency surface. The origin of the host telemetry is not established; the audit does not claim that host-level traffic was eliminated.

No SSL, proxy, telemetry, sandbox or approval setting was changed. The pip installation failure was not bypassed. Any future rendering attempt remains subject to automatic approval review.

## Refitting audit

The first smoke process was also blocked for unexpected host telemetry. Static inspection of smoke_stage7.py, neural_stage4.py, common.py, PINN/core.py and the imported near_term modules found no HTTP client, socket, telemetry, TensorBoard or W&B call. The only subprocess on the smoke execution path was read-only git rev-parse; it was removed and the already-captured initial commit is read from JSON instead. The revised numerical refit uses local CSV/checkpoint data and local output paths only, with no child-process launch. No security or network configuration is changed.

## Outcome

The isolated renderer subsequently completed normally, producing review PDFs and page previews. The revised subprocess-free smoke check also completed normally: the representative frozen-split refit and checkpoint replay matched archived predictions to 4.44e-16 nm maximum absolute difference, with the same selected epoch (1356). The blocked initial attempts remain documented; no outstanding approval for telemetry or external upload is assumed. No security settings were changed.
