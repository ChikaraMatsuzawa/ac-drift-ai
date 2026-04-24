# Migration Notes

This repository was bootstrapped from snapshots of:

- `ac-memory-sender`
- `ac-logger`

The migration intentionally does not include git history from source repositories.

## Compatibility target

- Keep telemetry payload schema compatible with existing sender/logger consumers.
- Keep existing runtime commands available from app directories.

## Follow-up tasks

1. Add CI for py_compile and lint.
2. Add Windows runner checks for shared-memory integration.
3. Add package-level tests for payload key compatibility.
