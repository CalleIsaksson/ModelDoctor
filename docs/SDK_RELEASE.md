# ModelDoctor SDK release

The project name is ModelDoctor and the distribution name is `modeldoctor-client`. The import remains `modeldoctor_client`. Verify availability on [PyPI](https://pypi.org/project/modeldoctor-client/) before the first release.

Set up a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) on the PyPI account that will own the project. Set the project name to `modeldoctor-client`, the GitHub owner to `CalleIsaksson`, the repository to `ModelDoctor`, the workflow filename to `sdk-release.yml`, and the environment to `pypi`. This authorizes GitHub Actions to publish without a stored PyPI token.

To publish a new version, update the version in `sdk/pyproject.toml` and `sdk/modeldoctor_client/__init__.py`. Wait for the CPU tests and SDK distribution checks on `main`. Dispatch **SDK distribution** on `main` with **publish** selected. Confirm the new version is visible on PyPI before switching the public install guide. Install it in a clean PyTorch environment and run the reference demo again.

The normal workflow builds a source distribution and a wheel, checks metadata and tests the wheel in Python 3.10, 3.12 and 3.14. Python 3.12 also runs the demo with CPU PyTorch. Until the first successful upload, use the [GitHub install instructions](../sdk/README.md).
