# Evaluation protocol

For future UniVTAC evaluations, follow the user-confirmed [shared protocol](../../../docs/reference/AdaViP/univtac_evaluation_protocol.md): default100 consecutive environment seeds per task, one episode per seed, default range1000000–1000099. Use matching seed lists for compared models, native success/early-stop semantics, and preserve valid failed outcomes. This is not one seed reset100times or100full evaluation repetitions.

Keep historical results under their original seed ranges and process settings. Explicit subsequent user instructions override these defaults. Record run-specific changes under `docs/logs/` or the shared AdaViP development logs.
