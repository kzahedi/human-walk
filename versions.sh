# The exact versions that belong together. install.sh fetches these and nothing else; a file whose checksum differs is refused.
YARS_VERSION=0.14.1
YARS_URL=https://github.com/kzahedi/YARS/releases/download/v$YARS_VERSION/yars-$YARS_VERSION-macos-arm64.tar.gz
YARS_SHA256=9ac4c57465a1e0e44ba9b7ea1ff0997c77f3c610f93e572752e1b3caba1fc6e3
POLAR_VERSION=0.2.0
POLAR_URL=https://github.com/kzahedi/POLAR/releases/download/v$POLAR_VERSION/polar_rl-$POLAR_VERSION-py3-none-any.whl
POLAR_SHA256=cfe5ca6122e0600baf717e547255d71fd4b70e1010c6cea113e9ba777ab50fbe
UV_VERSION=0.14.0
UV_URL=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz
UV_SHA256=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1
PYTHON_VERSION=3.12.11
