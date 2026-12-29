# BigRabbit model inspection

For a custom model inspection, read [the DMI extension contract](docs/dmi-extensions.md)
first. Describe the signal, token positions, output and verification before coding.

- Choose an existing signal and the smallest matching [extension point](docs/dmi-extensions.md#choose-the-extension-point).
  Copy its example into the application. Reuse the worker's DMI session.
- Keep observations read-only. For existing signals, leave model code, injection,
  scheduling, HTTP route registration and data transport unchanged.
- If the signal is missing, describe what must be exposed before proposing an
  engine change. Never disable Safety as a workaround.
- Follow the [verification steps](docs/dmi-extensions.md#verify-the-integration)
  for the chosen path and report what actually ran.

See [Contributing](CONTRIBUTING.md) for repository changes.
