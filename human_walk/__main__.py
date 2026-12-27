"""The commands of human-walk."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TRAINED, FIRST, SECOND = "trained-walk", "my-walk-1", "my-walk-2"
SCENE = {"seconds": 40, "path": "chance", "narrowest": 2.0, "slowest": 0.4, "stops": 0.35}  # what the trained robot is shown with
STANDS_FIRST = 0.001  # as "stops": it begins standing, as the trained robot has learned it, and practically never stops. With 0 it would have to walk at once
# Two lessons: first only to walk, then to walk well. With all costs for shaking, tipping and nodding, a smaller network and other
# settings of the learning, a robot that began with random numbers finished 18 of 40 ways after 12 million steps. And one that has to
# stand still from the beginning learns little more than to stand. The network and its learning are those of the trained robot.
LEARNING = json.loads((HERE / "trained" / "config.json").read_text())["method"]["settings"]
LESSONS = {
    FIRST: {"until": 12_000_000, "about": "walk along a path, from random numbers", "settings": LEARNING, "task": {"curves": "textbook", "looking": 0.0, "neck_ahead": 0.0, "waist_free": 8.0},
            "losses": {"jerky commands": {"weight": 0.5, "on": False}},
            "rewards": {"forward": 1.5, "like a person": 1.0, "swinging arms": 0.6, "sliding feet": -0.4, "loose body": 0, "straight elbows": 0, "shuffling": 0, "tipping pelvis": 0, "nodding chest": 0, "shaking body": 0}},
    SECOND: {"until": 8_000_000, "settings": {k: v for k, v in LEARNING.items() if k != "pretrain_steps"}, "about": "walk like a person, stand, set off, stop, stroll and take narrow curves", "task": {"stops": 0.2, "narrowest": 1.0, "slowest": 0.4, "likeness": 7.0},
             "losses": {"jerky commands": {"weight": 0.5, "on": True}}, "from_run": FIRST, "from_policy": "last", "exploration": 0.15},
}


def commands():
    from polar.commands import Commands

    return Commands()


def add_trained() -> None:
    """The trained walk becomes a run of this POLAR, so that the window shows it too."""
    from polar.commands import Commands
    from polar.run.folder import NOT_STARTED, read_json, write_json
    from polar.task import describe, load_task, settings_of

    folder = Commands().folder / TRAINED
    if (folder / "config.json").exists():
        return
    shutil.copytree(HERE / "trained", folder, dirs_exist_ok=True)
    (folder / "recordings").mkdir(exist_ok=True)
    config, task = read_json(folder / "config.json"), load_task("human_walk")
    shutil.copyfile(task.file(), folder / "task.py")
    write_json(folder / "task.json", describe(task, settings_of(task, config)).to_json())
    write_json(folder / "status.json", NOT_STARTED | {"state": "finished", "steps": config["until"], "message": "The walk that comes with human-walk", "time": time.time()})


def walk(run: str, scene: dict, window: bool, starts, speed: float = 1.0):
    """Lets the policy of a run walk and gives, for each start, how long it walked and why it ended."""
    from polar.policy import Policy
    from polar.task import load_task, make_env

    folder = commands().path(run)
    config = json.loads((folder / "config.json").read_text())
    file = folder / "policies" / "last.npz"
    if not file.exists():
        sys.exit(f"{folder.name} has not saved anything yet. Try again in a few minutes.")
    policy = Policy.load(file)
    env = make_env(load_task("human_walk"), config["task"]["settings"] | scene, window=window)
    per_second = env.info.steps_per_second
    try:
        for start in starts:
            seen, due, steps = env.reset(start), time.monotonic(), 0
            while True:
                step = env.step(policy.act(seen, explore=False)[0])
                seen, steps = step.observation, steps + 1
                if step.ended or step.timeout:
                    break
                if window:
                    due = max(due + 1 / per_second / speed, time.monotonic() - 0.2)
                    time.sleep(max(0, due - time.monotonic()))
            yield start, steps / per_second, step.ended
    finally:
        env.close()


def watch(run: str) -> int:
    from polar.yars import YarsError

    print(f"{run} walks in a new window along random ways, with changing speeds and stops. The arrow is the speed it is told, the ring the direction.\nTo end it, close that window or press Ctrl+C here.", flush=True)
    def leave(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, leave)  # so that YARS and its files are put away however this ends
    try:
        scene = SCENE if run == TRAINED else {"seconds": 40}  # one of their own shows what it has practised
        for start, seconds, ended in walk(run, scene, True, range(39, 100_000)):
            print(f"way {start}: {'walked ' if not ended else 'fell after '}{seconds:.0f} s", flush=True)
    except KeyboardInterrupt:
        pass
    except (YarsError, OSError) as e:
        if "stopped" not in str(e) and "clos" not in str(e).lower():
            raise
    return 0


def check() -> int:
    """Is everything there, and does the trained robot walk as it did when it was packed?"""
    add_trained()
    start, seconds, ended = next(walk(TRAINED, SCENE | {"seconds": 10, "stops": STANDS_FIRST}, False, [1]))
    print(f"The trained robot {'fell' if ended else 'walked'} {'after' if ended else 'for'} {seconds:.0f} s.")
    if ended:
        print("PROBLEM: it should not fall here. YARS, POLAR and the trained walk do not fit together.", file=sys.stderr)
    return 1 if ended else 0


def simulators() -> int:
    """As many robots at the same time as the computer has room for, at most 4."""
    return max(1, min(4, (os.cpu_count() or 4) - 4))


def learn(count: int | None, window: bool) -> int:
    c = commands()
    states = {r["run"]: r["state"] for r in c.status()["runs"]}
    run = SECOND if states.get(FIRST) == "finished" else FIRST
    lesson = LESSONS[run]
    if run in states:
        if states[run] in ("running", "starting", "paused"):
            print(f"{run} is learning already. ./human-walk status shows how it is doing.")
        elif states[run] == "finished":
            print("Both lessons are finished. ./human-walk watch my-walk-2 shows the robot. For more, open ./human-walk window and make a new run.")
            return 0
        else:
            if count and count != c.status(run)["simulators"]:
                c.change(run, simulators=count)
            c.start(run)
            print(f"{run} goes on learning.")
    else:
        c.new_run(name=run, task="human_walk", simulators=count or simulators(), until=lesson["until"], options={"solver_iterations": 50, "test_every": 100}, task_settings=lesson["task"], start=True,
                  **{k: lesson[k] for k in ("settings", "rewards", "losses", "from_run", "from_policy", "exploration") if k in lesson})
        print(f"{run} has begun. It learns to {lesson['about']}. This goes on in the background, also if this terminal is closed; the computer must stay awake.")
    if window:
        show_window()
    return 0


def show_window() -> None:
    add_trained()
    with open(Path(os.environ["POLAR_HOME"]) / "window.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The window of POLAR is open already.")
            return
    log = open(Path(os.environ["POLAR_HOME"]) / "window.log", "a")
    subprocess.Popen([sys.executable, "-m", "polar"], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    print("The window of POLAR opens.")


def status() -> int:
    c, found = commands(), False
    for r in c.status()["runs"]:
        if r["run"] == TRAINED:
            continue
        found, s = True, c.status(r["run"])
        last, rate = s["last"], s.get("steps_per_second") or 0
        print(f"{r['run']}: {r['state']}, {r['steps']:,} of {r['until']:,} steps", end="")
        print(f", about {(r['until'] - r['steps']) / rate / 60:.0f} minutes left" if r["state"] == "running" and rate else "")
        if last.get("episode length"):
            print(f"  on average it now stays on its feet for {last['episode length'] / 50:.1f} of 20 s")
        if r["message"] and r["state"] != "running":
            print(f"  {r['message']}")
    if not found:
        print("No robot of your own is learning yet. ./human-walk learn begins.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="./human-walk", description="A humanoid robot that learns to walk like a person.")
    does = parser.add_subparsers(dest="does", required=True, metavar="command")
    one = does.add_parser("watch", help="see the trained robot walk, or one of your own: watch my-walk-1")
    one.add_argument("run", nargs="?", default=TRAINED)
    one = does.add_parser("learn", help="let a new robot learn from random numbers; when it has finished, the same command begins the second lesson")
    one.add_argument("--simulators", type=int, help="how many robots learn at the same time (at most 4, fewer on a small computer)")
    one.add_argument("--no-window", action="store_true", help="do not open the window of POLAR")
    does.add_parser("status", help="how the learning is going")
    does.add_parser("stop", help="save the robot that is learning and stop. learn goes on with it")
    does.add_parser("window", help="open POLAR with learning curves, rewards, the network and settings")
    does.add_parser("help", help="show this")
    does.add_parser("check", help="test whether everything is installed properly")
    does.add_parser("mcp", help="let Claude use POLAR; started by Claude itself")
    if sys.argv[1:2] == ["polar"]:  # everything else that POLAR can do
        from polar.__main__ import main as polar

        return polar(sys.argv[2:])
    given = parser.parse_args()
    if given.does == "help":
        parser.print_help()
        return 0
    if given.does == "watch":
        if given.run == TRAINED:
            add_trained()
        return watch(given.run)
    if given.does == "learn":
        return learn(given.simulators, not given.no_window)
    if given.does == "status":
        return status()
    if given.does == "stop":
        working = [r["run"] for r in commands().status()["runs"] if r["state"] in ("running", "starting", "paused")]
        for run in working:
            commands().stop(run)
            print(f"{run} is saved and stopped.")
        print("" if working else "No robot is learning.", end="" if working else "\n")
        return 0
    if given.does == "window":
        show_window()
        return 0
    if given.does == "mcp":
        from polar.mcp import main as mcp

        return mcp() or 0
    return check()


if __name__ == "__main__":
    from polar.run.folder import Problem

    try:
        sys.exit(main())
    except Problem as e:
        sys.exit(str(e))
