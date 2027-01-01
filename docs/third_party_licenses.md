# Third-party licences

Runtime packages of the locked environment on Windows, without PyTorch and without
development tools. The licence is what each package states in its own metadata, read on
2026-12-31. This list is an engineering inventory, not legal advice.

**AutoTrace AI itself has no licence yet.** Until its owner chooses one, others may not reuse
the code, although the repository is public.

Packages that are not under a permissive licence:

- `pygame-ce` (LGPL): a dependency of HighwayEnv. It is used unchanged as a separate
  package. Whoever distributes the container image distributes it too and must keep its
  licence text and let users replace it.
- `certifi`, `meteorjson` (MPL 2.0, in part): used unchanged. Changes to their files would have
  to be published.

The container image also contains Debian and Python under their own licences. Development
tools are not part of a deployment and are not listed.

| Package | Version | Licence |
|---|---|---|
| `altair` | 6.4.0 | BSD-3-Clause |
| `annotated-types` | 0.8.0 | MIT |
| `anyio` | 4.17.0 | MIT |
| `attrs` | 26.1.0 | MIT |
| `certifi` | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) |
| `charset-normalizer` | 3.5.3 | MIT |
| `click` | 8.5.1 | BSD-3-Clause |
| `cloudpickle` | 3.1.3 | BSD-3-Clause |
| `contourpy` | 1.3.3 | BSD License |
| `cycler` | 0.12.1 | BSD License |
| `distro` | 1.9.0 | Apache Software License |
| `duckdb` | 2.0.1 | MIT License |
| `farama-notifications` | 0.0.6 | MIT License |
| `fonttools` | 4.69.1 | MIT |
| `gymnasium` | 1.4.0 | MIT License |
| `h11` | 0.16.0 | MIT License |
| `highway-env` | 1.12.2 | MIT |
| `httpcore` | 1.0.9 | BSD-3-Clause |
| `httpcore2` | 2.18.4 | BSD-3-Clause |
| `httpx` | 0.29.0 | BSD-3-Clause |
| `httpx2` | 2.18.4 | BSD-3-Clause AND MIT |
| `idna` | 3.22 | BSD-3-Clause |
| `itsdangerous` | 2.2.0 | BSD License |
| `jinja2` | 3.1.6 | BSD License |
| `jiter` | 0.21.0 | MIT |
| `joblib` | 1.6.0 | BSD-3-Clause |
| `jsonpatch` | 1.49 | BSD-3-Clause |
| `jsonpointer` | 3.13 | BSD-3-Clause |
| `jsonschema` | 4.26.0 | MIT |
| `jsonschema-specifications` | 2025.9.1 | MIT |
| `kiwisolver` | 1.5.1 | BSD License |
| `langchain-core` | 1.9.8 | MIT License |
| `langchain-openai` | 1.8.11 | MIT License |
| `langchain-protocol` | 0.0.22 | MIT License |
| `langgraph` | 1.3.6 | MIT |
| `langgraph-checkpoint` | 4.4.2 | MIT |
| `langgraph-prebuilt` | 1.2.0 | MIT |
| `langgraph-sdk` | 0.4.17 | MIT |
| `langsmith` | 0.18.4 | MIT |
| `markupsafe` | 3.0.4 | BSD-3-Clause |
| `matplotlib` | 3.11.2 | Python Software Foundation License |
| `meteorjson` | 3.13.0 | MPL-2.0 AND (Apache-2.0 OR MIT) |
| `narwhals` | 2.31.0 | MIT |
| `numpy` | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `openai` | 3.77.0 | Apache-2.0 |
| `ormsgpack` | 1.13.1 | Apache-2.0 OR MIT |
| `packaging` | 26.4 | Apache-2.0 OR BSD-2-Clause |
| `pandas` | 3.1.2 | BSD-3-Clause |
| `pillow` | 13.0.0 | MIT-CMU |
| `plotly` | 7.3.0 | MIT |
| `protobuf` | 7.37.1 | BSD-3-Clause |
| `pyarrow` | 26.0.1 | Apache-2.0 |
| `pydantic` | 2.14.4 | MIT |
| `pydantic-core` | 2.50.5 | MIT |
| `pydeck` | 0.9.4 | Apache License 2.0 |
| `pygame-ce` | 2.5.8 | GNU Library or Lesser General Public License (LGPL) |
| `pyparsing` | 3.3.3 | MIT |
| `python-dateutil` | 4.0.0 | BSD-3-Clause |
| `python-multipart` | 0.0.37 | Apache-2.0 |
| `pyyaml` | 6.0.5 | MIT License |
| `referencing` | 0.37.0 | MIT |
| `regex` | 2026.12.32 | Apache-2.0 AND CNRI-Python |
| `requests` | 2.34.2 | Apache Software License |
| `requests-toolbelt` | 1.0.0 | Apache Software License |
| `rpds-py` | 2026.9.1 | MIT |
| `scikit-learn` | 1.9.1 | BSD-3-Clause |
| `scipy` | 1.17.1 | BSD License |
| `sniffio` | 1.3.1 | MIT License; Apache Software License |
| `starlette` | 1.11.2 | BSD-3-Clause |
| `streamlit` | 1.69.0 | Apache-2.0 |
| `tenacity` | 9.2.1 | Apache-2.0 |
| `threadpoolctl` | 3.8.0 | BSD-3-Clause |
| `tiktoken` | 0.14.0 | MIT License |
| `truststore` | 0.10.5 | MIT |
| `typing-extensions` | 4.16.0 | PSF-2.0 |
| `typing-inspection` | 0.4.5 | MIT |
| `tzdata` | 2026.6 | Apache-2.0 |
| `urllib3` | 2.8.1 | MIT |
| `uuid-utils` | 1.3.0 | BSD-3-Clause |
| `uvicorn` | 0.58.0 | BSD-3-Clause |
| `watchdog` | 7.1.1 | Apache-2.0 |
| `websockets` | 17.4 | BSD-3-Clause |
| `xxhash` | 4.1.0 | BSD-2-Clause |
| `zstandard` | 0.26.0 | BSD-3-Clause |
