# Actuator Studio

Actuator Studio is the browser web interface and local FastAPI + SSE Job API server (`actuator ui` and `actuator serve`) for [`actuator-train`](https://pypi.org/project/actuator-train/).

## Install

```bash
pip install actuator-studio
```

Or install it alongside a hardware training extra via `actuator-train[app]`:

```bash
# NVIDIA GPU (Linux / WSL2)
pip install "actuator-train[cuda,app]"

# Apple Silicon Mac (native MLX)
pip install "actuator-train[mlx,app]"
```

Then start the web interface:

```bash
actuator ui
```

Or run the local Job API server without opening a browser:

```bash
actuator serve
```

## License & Source

Actuator Studio (`actuator-studio`) is licensed under the GNU Affero General Public License, version 3 only (**AGPL-3.0-only**; see `COPYING`). The core CLI, Python SDK, training engines, and recipes ship separately in [`actuator-train`](https://pypi.org/project/actuator-train/) under **Apache-2.0**.

Full source code — including the React, TypeScript, and Vite frontend source (`actuator/ui/web/`) and the server (`actuator/server/`) — is published at <https://github.com/IluvatarLabs/actuator>.
