#!/bin/zsh
# Installs everything human-walk needs into the folder .installed beside this file, and nothing anywhere else.
#   ./install.sh                 fetch the ready-made YARS
#   ./install.sh --build-yars    build YARS from its source instead (needs Xcode's command line tools)
# It can be run again at any time and goes on where it stopped. To get rid of everything, delete the folder human-walk.
set -e -o pipefail
cd ${0:a:h}; HERE=$PWD; IN=$HERE/.installed; source ./versions.sh
say() { print -r -- "== $*"; }
stop() { print -r -- "PROBLEM: $*" >&2; exit 1; }
trap 'print -r -- "PROBLEM: the installation stopped in line $LINENO. Nothing outside of $HERE was changed. Run ./install.sh again to go on." >&2' ZERR

[[ $(uname -s) == Darwin ]] || stop "human-walk needs a Mac. Linux is not supported yet."
[[ $(sysctl -n hw.optional.arm64 2>/dev/null) == 1 ]] || stop "human-walk needs a Mac with an Apple chip (M1 or newer)."
[[ $(sw_vers -productVersion | cut -d. -f1) -ge 14 ]] || stop "human-walk needs macOS 14 or newer. This is $(sw_vers -productVersion)."
[[ $(df -g . | awk 'NR==2{print $4}') -ge 5 ]] || stop "human-walk needs 5 GB of free space."
mkdir -p $IN/downloads

# fetch <address> <checksum> <file>. HUMAN_WALK_SOURCES is a folder that may already hold the files, to try a version before it is published.
fetch() {
  local to=$IN/downloads/$3
  if [[ ! -f $to ]]; then
    if [[ -n $HUMAN_WALK_SOURCES && -f $HUMAN_WALK_SOURCES/$3 ]]; then cp $HUMAN_WALK_SOURCES/$3 $to.part
    else
      print "fetching $3"
      curl -fsSL --retry 3 -o $to.part $1 || true  # some versions of curl say that all is well after an error
      [[ -s $to.part ]] || stop "$3 could not be fetched from $1. Is there an internet connection?"
    fi
    mv $to.part $to
  fi
  [[ $(shasum -a 256 $to | cut -d' ' -f1) == $2 ]] || { rm $to; stop "$3 is damaged or is not the expected file. Run ./install.sh again; if it happens again, do not use it."; }
}

say "1 of 4: Python $PYTHON_VERSION"
UV=$IN/uv-$UV_VERSION/uv
if [[ ! -x $UV ]]; then
  fetch "$UV_URL" "$UV_SHA256" uv-aarch64-apple-darwin.tar.gz
  mkdir -p $IN/uv-$UV_VERSION; tar -xzf $IN/downloads/uv-aarch64-apple-darwin.tar.gz -C $IN/uv-$UV_VERSION --strip-components 1
fi
export UV_PYTHON_INSTALL_DIR=$IN/python UV_CACHE_DIR=$IN/cache UV_NO_CONFIG=1 UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_BIN=0
PY=$IN/venv/bin/python
[[ -x $PY ]] || $UV venv --quiet --python $PYTHON_VERSION $IN/venv

say "2 of 4: POLAR $POLAR_VERSION, the learning. This is the largest part and takes a few minutes"
WHEEL=polar_rl-$POLAR_VERSION-py3-none-any.whl
fetch "$POLAR_URL" "$POLAR_SHA256" "$WHEEL"
$UV pip install --quiet --python $PY -r requirements.txt $IN/downloads/$WHEEL
$UV pip install --quiet --python $PY --no-deps --editable .

say "3 of 4: YARS $YARS_VERSION, the simulator"
YARS=$IN/yars-$YARS_VERSION
if [[ $1 == --build-yars ]]; then
  xcode-select -p >/dev/null 2>&1 || stop "building YARS needs Xcode's command line tools. Install them with: xcode-select --install"
  $UV pip install --quiet --python $PY cmake pkgconf
  [[ -d $IN/yars-source ]] || git clone --quiet --depth 1 --branch v$YARS_VERSION ${YARS_GIT:-https://github.com/kzahedi/YARS.git} $IN/yars-source
  PATH=$IN/venv/bin:$PATH PKG_CONFIG=$IN/venv/bin/pkgconf $IN/yars-source/scripts/release/macos.sh $YARS_VERSION
  rm -rf $YARS; mkdir $YARS; tar -xzf $IN/yars-source/build-release/yars-$YARS_VERSION-macos-arm64.tar.gz -C $YARS --strip-components 1
elif [[ ! -x $YARS/bin/yars ]]; then
  fetch "$YARS_URL" "$YARS_SHA256" yars-$YARS_VERSION-macos-arm64.tar.gz
  rm -rf $YARS.part; mkdir $YARS.part; tar -xzf $IN/downloads/yars-$YARS_VERSION-macos-arm64.tar.gz -C $YARS.part --strip-components 1; mv $YARS.part $YARS
fi
ln -sfn yars-$YARS_VERSION $IN/yars
rm -rf $IN/cache  # copies of what is installed now

say "4 of 4: the trained robot walks for 10 seconds without a window, as a test"
./human-walk check
print
say "Installed. Now:"
print "  ./human-walk watch    see the trained robot walk"
print "  ./human-walk learn    let a new robot learn from the beginning"
