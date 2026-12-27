# For AI agents

The person who asked you may never have used a terminal, Python or a robot simulator. Do the work for them, and tell them in short, plain sentences what happens and what they will see. This file is all you need for that.

## What this is

A humanoid robot, 1.75 m and 72 kg, that learns to walk like a person. The simulator YARS moves its body, the program POLAR trains its neural network, and this folder brings the robot, the task and a trained network.

## Install and begin

Work in the folder of this file. If it is not on the computer yet: `git clone https://github.com/kzahedi/human-walk.git` (without git: `curl -L https://github.com/kzahedi/human-walk/archive/refs/heads/main.tar.gz | tar xz`).

1. Tell the person: it needs a Mac with an Apple chip, macOS 14 or newer, 5 GB of space, and it downloads about 400 MB. Everything stays in this folder.
2. Run `./install.sh`. It takes a few minutes, so give it a time limit of 20 minutes or run it in the background. It has worked if it ends with "Installed." and the line "The trained robot walked for 10 s." is above that.
3. Run `./human-walk watch` in the background: it goes on until its window is closed, and prints a line after each way of 40 seconds. Ask the person to close the window when they have seen enough, or end the command yourself with the usual signal (SIGTERM). Tell the person that a window with the walking robot opens, what the arrow (the speed it is told) and the ring (the direction) mean, and that they can turn the view with the mouse. Let them look before you go on.
4. When they have seen it, run `./human-walk learn`, without asking again if they have already asked for the first run. It returns after some seconds, the learning goes on in the background, and the window of POLAR opens. That window can be closed at any time; the learning goes on. Tell them before you start how long it takes (about 45 minutes on a Mac mini with M4 chip) and what to expect: at first the robot only falls or stands stiffly; after a while it stumbles; walking comes later. The return, the number in the curves, begins far below 0 and rises. The test of the untrained robot at update 0 can look better than that, because it earns a little by just standing. `./human-walk status` shows the time that is left, about half a minute after the start. The computer must stay awake and plugged in.
5. When the first lesson has finished, the same command `./human-walk learn` begins the second one, about 30 minutes: standing, setting off, stopping and narrow curves.

## Commands

| Command | What it does |
|---|---|
| `./human-walk watch` | shows the trained robot. `watch my-walk-1` shows their own, also while it learns |
| `./human-walk learn` | begins the next lesson, or goes on with one that was stopped. `--simulators 2`: only so many robots at the same time (at most 4), which leaves more of the computer free; `--no-window`: without the window of POLAR |
| `./human-walk status` | how far it is, and how long it still takes |
| `./human-walk stop` | saves and stops the learning. Nothing is lost, and the window stays open |
| `./human-walk window` | the window of POLAR: learning curves, rewards, the network, settings |
| `./human-walk check` | tests the installation again |
| `./human-walk polar ...` | every other command of POLAR; `./human-walk polar --help` lists them |

After the installation, `.mcp.json` lets Claude Code control POLAR directly (it asks the person once). You do not need that for the steps above.

## Rules

- Never use `sudo`, and do not install anything outside of this folder. Nothing here needs it.
- Do not change `versions.sh`: the versions belong together. If a checksum is wrong, stop and tell the person; do not go around the check.
- Never delete `.installed/polar/runs` without asking. That is what their robots have learned.
- Do not start several runs at the same time. One uses most of the processor.
- Report what you saw, not what should have happened. Falling robots at the beginning are normal; say so.

## If something goes wrong

| What you see | What to do |
|---|---|
| "could not be fetched" | Check the internet connection, then run `./install.sh` again. It goes on where it stopped |
| The ready-made YARS cannot be fetched or does not start | `./install.sh --build-yars`. This builds it in about 5 to 20 minutes and needs Xcode's command line tools (`xcode-select --install`, which the person has to confirm in a window) |
| `check` says that the robot fell | Delete `.installed/yars-*` and `.installed/downloads`, install again, and report it if it stays: https://github.com/kzahedi/human-walk/issues |
| `watch` opens no window | It needs the screen: it does not work over ssh. Try it in the app Terminal on the Mac itself |
| The learning is very slow | Other programs need the processor, or the Mac runs on battery. `./human-walk stop`, then `./human-walk learn` |
| A robot of theirs still falls after the first lesson | Learning depends on chance. In the window, a new run with another number for the random start often does better |

Logs: `.installed/polar/runs/<run>/runner.log` and `.installed/polar/window.log`.

## If they want to change something

- Rewards and settings can be changed in the window of POLAR while the robot learns, or by you with `./human-walk polar --help`.
- `human_walk/body.py`: the robot's task, what earns a reward and what costs. `human_walk/path.py`: following the path. `human_walk/humanoid.json`: the body. `human_walk/people.json`: how people walk.
- Change one thing at a time and compare it with the run before. A new body needs a new run from the beginning.
- Tests: `.installed/uv-*/uv pip install --python .installed/venv/bin/python pytest`, then `.installed/venv/bin/python -m pytest tests`.
