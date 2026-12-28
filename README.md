# human-walk

A humanoid robot teaches itself to walk like a person: along winding paths, at changing speeds, with stops in between. You can watch the trained robot, and let a new one learn from nothing on your own Mac.

[![A white humanoid robot walks along a line on the ground](doc/video.jpg)](https://www.youtube.com/watch?v=ZCvJdBOFzvo)

**[Watch how it learned to walk](https://www.youtube.com/watch?v=ZCvJdBOFzvo)** (video, 2:48): from its first fall to a random way with stops, with its neural network beside it.

**[A minute of its walk, rendered in Blender](https://www.youtube.com/watch?v=FDYlXsFuEdo)**, and [the same with Svenja](https://www.youtube.com/watch?v=k7mSkt_nWgU), a simulated ant that learned to walk with the same tools.

You need no experience. An AI agent such as [Claude Code](https://claude.com/claude-code) can do everything for you.

## Let an agent do it

Open your agent and write:

> Get https://github.com/kzahedi/human-walk, read its AGENTS.md, install it and show me the walking robot. Then start the first run.

## Or do it yourself

```sh
git clone https://github.com/kzahedi/human-walk.git
cd human-walk
./install.sh
./human-walk watch
./human-walk learn
```

You need a Mac with an Apple chip, macOS 14 or newer and 5 GB of space. The installation downloads about 400 MB and stays inside the folder: to remove everything, delete the folder.

## What you will see

**`watch`** shows the trained robot. The arrow on the ground is the speed it is told, the ring with the tip is the direction, and the line is the path. Each round is another path.

**`learn`** begins with a network of random numbers. The robot falls at once, over and over again. Then it learns to stay up, to stumble, and to walk. There are two lessons, one after the other with the same command:

| Lesson | Practice | What it learns |
|---|---|---|
| `my-walk-1` | 12 million steps | to walk along a path from random numbers |
| `my-walk-2` | 8 million steps | to stand, set off, stop, stroll and take narrow curves |

On a Mac mini with M4 chip and 4 simulators, the first lesson took 46 minutes and the second 31. In our test, the robot then finished 39 of 40 walks of 20 seconds after each lesson. With many stops on the way it was 34 of 40 after the second. Learning is partly chance, so yours may do a little better or worse.

The window of [POLAR](https://github.com/kzahedi/POLAR) shows the learning live: rewards, the network, and the robot itself. `./human-walk status` says how long it still takes, and `./human-walk stop` saves and stops at any time.

## How it works

- **The body** is a simulated robot of 1.75 m and 72 kg with 31 joints. The simulator [YARS](https://github.com/kzahedi/YARS) calculates how its motors, weight and feet act on each other.
- **The brain** is a small neural network: 63 numbers go in (joint angles, contact of the feet, tilt, the wanted speed and direction), 21 come out (where each joint shall go), 50 times a second.
- **The learning** is called reinforcement learning (PPO). The robot tries something, gets rewards and costs, and does more of what paid off. Walking forward, staying on the path and moving the legs like a person earn something; falling, sliding feet, hard steps and shaking cost something.
- **What is like a person** comes from measurements: the average joint movements of 42 people at different walking speeds.

## How good is it?

The trained robot, tested in the simulator:

- 331 of 332 test walks of 20 seconds without a fall, on straight and winding ways, circles and in stopping tests.
- Its legs are on average 2 to 3 degrees away from those of an average person.
- It is not perfect: it walks 6 to 10 percent slower than it is told, 3 of 400 starts from standing ended in a fall, and so did 1 of 80 walks of 26 seconds with many stops on narrow ways.

The two lessons do not reach this level. The trained robot went through about 25 further lessons, each with one change, over two days. The second lesson uses its final rewards; the first uses gentler ones, because a robot that knows nothing hardly learns to walk with the strict ones.

## Licence and sources

The code is under the MIT licence. Data and sources: see [CREDITS.md](CREDITS.md).
