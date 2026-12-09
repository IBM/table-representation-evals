# Local deployment and security

Studio is a local research demonstration. The launcher binds to `127.0.0.1`; it does not provide authentication, authorization, or a hardened multi-user service. Do not expose the API directly to an untrusted network. Exported evidence can contain model inputs and local paths; review it before sharing.

Pinned sources, hashes, and provenance checks detect identity changes. They are not a security audit of every dependency/artifact. Only load models and fitted artifacts from trusted sources, and keep private data out of public reports.

Data and model availability responses and runtime identity conflicts direct you to the Studio server log for diagnostics. The log retains the underlying exception, which can include local paths or other private details; review it before sharing.

CSV intake keeps located validation diagnostics and deliberate rejection guidance in the response. Unexpected intake failures return a stable error and retain details in the server log. Portable inspection reports which source, dataset, recipe, or data prerequisite could not be verified without returning caught exception text; unexpected inspection and reproduction failures follow the same logging boundary. A failed import response can follow a successful local save, so inspect the current catalog and preview again before retrying.

## Report a vulnerability privately

Follow the enclosing project's [IBM security policy](https://github.com/IBM/.github/blob/main/SECURITY.md). It describes private reporting through GitHub and the IBM Product Security Incident Response Team (PSIRT). Do not report vulnerabilities through public issues.

Include the affected commit/component, a minimal reproduction, and observed impact. Studio follows the project's reporting process and does not establish a separate security policy or release-approval requirement.
