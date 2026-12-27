"""The humanoid robot walks along a path that is painted on the ground, at a wanted speed. It can learn this from random numbers."""

from math import atan2, ceil, cos, degrees, exp, hypot, pi, radians, sin, sqrt

import numpy as np

from polar.api import Setting
from polar.task import Highlight, Video, end, measure, observation, reward
from human_walk.body import Humanoid

STEP = 0.05  # m between two points of a path
SETS_OFF = 0.06  # of a stride: both feet are on the ground, and the right one is about to swing. Half a stride later it is the left one
NORMAL = 1.3  # m/s, how fast people like to walk; the curves of the joints are from this speed


def turned_by(a: float, b: float) -> float:
    """From b to a in degrees, -180 to 180."""
    return (a - b + 180) % 360 - 180


class OnAPath(Humanoid):
    """A humanoid robot follows a path. In each moment it is told a wanted velocity and a wanted direction of its front; YARS shows them as an arrow and a ring on the ground."""

    name = "humanoid path"
    video = Video("to follow a path", Humanoid.video.feet, (Highlight("Speed", "speed along the path", "{:.1f} m/s", seconds=5), Highlight("Distance from the path", "beside the path", "{:.0f} cm", 100, seconds=5)))
    camera = (4.4, 2.5, 2.6), (0, 0, 0.4)  # further away than for walking, so that the whole arrow is seen, wherever it points
    settings = (
        *Humanoid.settings,
        Setting("path", "choice", "chance", "chance: another winding path in each episode, for learning. The others are to look at what it can do", choices=("chance", "straight", "circle", "eight", "slalom"), live=False),
        Setting("narrowest", "number", 2.0, "Radius of the narrowest curves. People slow down below about 1.5 m", 0.5, 20, unit="m", live=False),
        Setting("slowest", "number", 0.7, "The wanted speed changes every few seconds between this and the top speed", 0.1, 4, unit="m/s", live=False),
        Setting("hard", "number", 0.3, "Share of the episodes with the hardest that it shall learn: the narrowest curves, long ones and from the start on, nearly at top speed. Only for the path chance, where this is rare otherwise", 0, 1, live=False),
        Setting("suited", "number", 0.4, "How much the time for a stride follows the speed, as in people, who take shorter and slower steps when they stroll: time = rhythm * (1.3 m/s / speed) ** suited. The movements of the legs get smaller as well. 0: the same rhythm at every speed", 0, 1, live=False),
        Setting("stops", "number", 0.0, "It begins standing and sets off after a moment, and with this chance it shall stop and stand for a while whenever the wanted speed changes. 0: it shall walk at once and all the time. A robot that begins from random numbers needs 0, otherwise it hardly learns more than to stand; one that walks already learns it quickly with 0.2", 0, 1, live=False),
        Setting("curve_pull", "number", 0.7, "It is told to slow down before narrow curves, as people do, so that the pull to the outside stays below this: 1.2 m/s in a curve of 2 m, 0.8 in one of 1 m. 0: as fast as on the straight", 0, 10, unit="m/s²", live=False),
        Setting("look_ahead", "number", 0.7, "It is sent to the point of the path that is this far in front of it. Small values bring it back to the path sooner, but make it sway", 0.1, 5, unit="m", live=False),
    )
    mirrored = (*Humanoid.mirrored, "wanted speed sideways", "wanted turning")

    share, waiting = 1.0, False  # how much it walks, and whether the clock holds still

    # ---- The path

    def begin(self) -> None:
        self.way: np.ndarray | None = None
        self.share, self.waiting = 1.0, False
        if self.stops > 0:
            self.phase, self.share, self.waiting = (SETS_OFF + 0.5 * self.rng.integers(2)) % 1, 0.0, True
        self.strayed = self.speed_off = self.astray = 0.0
        super().begin()
        self.show_path(self.way[:: ceil(0.1 / STEP)])

    def lay(self) -> None:
        """The path begins under the robot and leads straight on at first."""
        n = int((self.top_speed * self.seconds + 4) / STEP)
        s, r = np.arange(n) * STEP, max(self.narrowest, 0.5)
        self.is_hard = self.path == "chance" and self.hard > 0 and self.rng.random() < self.hard
        if self.path == "straight":
            bend = np.zeros(n)
        elif self.path == "circle":
            bend = np.full(n, 1 / r)
        elif self.path == "eight":
            bend = np.where((s - 1) % (4 * pi * r) < 2 * pi * r, 1 / r, -1 / r)
        elif self.path == "slalom":
            bend = np.sin((s - 1) / r) / r
        elif self.is_hard:
            corners = np.cumsum(np.r_[1.0, self.rng.uniform(3, 12, n // 20)])
            sides = self.rng.choice((-1, 1)) * np.where(np.arange(len(corners)) % 2, -1, 1)  # one curve to the left, the next to the right
            bend = sides[np.searchsorted(corners, s, "right") - 1] / r
        else:
            corners = np.cumsum(np.r_[1.0, self.rng.uniform(1, 4, n // 20)])
            bend = np.interp(s, corners, self.rng.uniform(-1, 1, len(corners)) / r)
        bend = np.where(s < 1, 0, bend)
        wide = int(0.6 / STEP)  # nobody can change from a curve to the left to one to the right at once
        bend = np.convolve(np.pad(bend, wide // 2, mode="edge"), np.full(wide + 1, 1 / (wide + 1)), "valid")
        a = np.cumsum(bend) * STEP
        self.bend, self.heading = bend, np.degrees(a)
        self.way = np.array([self.x, self.y]) + np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * STEP, 0) - [STEP, 0]
        self.at = 0
        self.wanted_speed = self.next_speed = self.any_speed()
        self.change = self.rng.uniform(3, 6)
        if self.stops > 0:
            self.wanted_speed = self.next_speed = 0.0
            self.change = self.rng.uniform(0.3, 1.5)

    def any_speed(self) -> float:
        if self.is_hard:
            return self.rng.uniform(0.9, 1) * self.top_speed
        return self.rng.uniform(min(self.slowest, self.top_speed), self.top_speed) if self.path == "chance" else self.top_speed

    def aim(self) -> None:
        if self.way is None:
            self.lay()
        near = slice(max(0, self.at - 10), self.at + 20)  # it may cross its own path
        self.at = near.start + int(np.argmin(np.hypot(*(self.way[near] - (self.x, self.y)).T)))
        a, (px, py) = radians(self.heading[self.at]), self.way[self.at]
        self.beside = (self.y - py) * cos(a) - (self.x - px) * sin(a)  # m, to the left of the path
        gx, gy = self.way[min(self.at + round(self.look_ahead / STEP), len(self.way) - 1)] - (self.x, self.y)
        long = hypot(gx, gy) or 1.0
        self.to = gx / long, gy / long
        self.front = float(self.heading[min(self.at + 4, len(self.way) - 1)])  # a little ahead, as people look into a curve
        self.off = turned_by(self.yaw, self.front)
        if self.time >= self.change:
            stop = self.stops > 0 and self.next_speed > 0 and self.rng.random() < self.stops
            self.next_speed, self.change = (0.0, self.time + self.rng.uniform(2, 4)) if stop else (self.any_speed(), self.time + self.rng.uniform(3, 6))
        goal = self.next_speed
        if self.curve_pull and (bend := float(np.abs(self.bend[self.at : self.at + 20]).max())) > 0:  # the next metre
            goal = min(goal, sqrt(self.curve_pull / bend))
        self.wanted_speed += 0.03 * (goal - self.wanted_speed)
        self.show_target(self.wanted_speed * self.to[0], self.wanted_speed * self.to[1], self.front)

    def way_ahead(self, far: float) -> float:
        return float(self.heading[min(max(self.at + round(far / STEP), 0), len(self.heading) - 1)])

    def gaze(self) -> float:
        """It looks at the point of the path where it will be in 2 s, at least 1 m ahead."""
        px, py = self.way[min(self.at + round(max(1.0, 2 * self.wanted_speed) / STEP), len(self.way) - 1)]
        return degrees(atan2(py - self.y, px - self.x))

    def stride(self) -> tuple[float, float, float]:
        if not self.suited or self.way is None:
            return super().stride()
        v = max(self.wanted_speed, 0.4) / NORMAL
        return self.rhythm * v**-self.suited, 0.63 + 0.37 * v, 0.8 + 0.2 * v

    def brisk(self) -> float:
        return min(1.0, self.wanted_speed / NORMAL) if self.way is not None else 1.0

    def told_speed(self) -> float:
        return self.wanted_speed if self.way is not None else self.top_speed

    def walks(self) -> float:
        return self.share

    def run_the_clock(self) -> None:
        """It runs by itself in the rhythm of the setting. Here it gets faster or slower, or holds still while the robot stands."""
        rate = 1 / self.stride()[0] / self.steps_per_second
        if self.stops > 0:
            stand, before = self.next_speed == 0 and self.wanted_speed < 0.25, self.turn(self.rhythm) - 1 / self.rhythm / self.steps_per_second
            if not stand:
                self.waiting = False
            elif not self.waiting and (left := (SETS_OFF - before) % 0.5) <= rate:  # the step is finished
                rate, self.waiting = left, True
            elif self.waiting:
                rate = 0.0
            self.share += 0.08 * ((not self.waiting) - self.share)
        self.phase = (self.phase + rate - 1 / self.rhythm / self.steps_per_second) % 1

    def after_step(self) -> None:
        self.run_the_clock()
        super().after_step()
        if self.time > 2:
            self.strayed += abs(self.beside)
            self.astray += abs(self.off)
            self.speed_off += abs(self.pace - self.wanted_speed)

    # ---- What it is told, from its own point of view

    def _wanted(self) -> tuple[float, float]:
        a = radians(self.yaw)
        x, y = self.to
        return self.wanted_speed * (x * cos(a) + y * sin(a)), self.wanted_speed * (y * cos(a) - x * sin(a))

    @observation(-2, 2, "m/s")
    def wanted_speed_forward(self) -> float:
        return self._wanted()[0]

    @observation(-1, 1, "m/s")
    def wanted_speed_sideways(self) -> float:
        return self._wanted()[1]

    @observation(-1, 1, "rad/s")
    def wanted_turning(self) -> float:
        """What the curve asks for."""
        return self.wanted_speed * float(self.bend[min(self.at + 4, len(self.bend) - 1)])

    # ---- Reward: what is different from walking straight on

    @reward(2.5)
    def forward(self) -> float:
        """How close the speed in the wanted direction is to the wanted one, over about half a second: 1 for the same, 0 if it is half as quick or half as quick again. When it stands or sets off, 0 at 0.3 m/s more or less."""
        return max(-1.0, 1 - 2 * abs(self.pace - self.wanted_speed) / (max(self.wanted_speed, 0.6) if self.stops > 0 else self.wanted_speed))

    @reward(0.8)
    def on_the_path(self) -> float:
        """How close it is to the path: 1 on it, 0.4 at 30 cm beside it."""
        return exp(-((self.beside / 0.31) ** 2))

    @reward(1.0)
    def facing_the_way(self) -> float:
        """How well its front points where it shall: 1 for exactly there, 0.8 at 10 degrees, 0.4 at 20. Without it, the robot goes sideways through long curves until it stumbles."""
        return exp(-((self.off / 21) ** 2))

    @reward(-0.5)
    def off_course(self) -> float:
        """Its front turned away from the wanted direction, or drifting sideways."""
        return min(1.0, abs(self.off) / 30) / 2 + min(1.0, abs(self.aside) / 0.3) / 2

    @reward(-30)
    def failed(self) -> float:
        """1 in the step in which it falls, turns round, walks backwards or loses the path."""
        return float(self.fell() or self.turned_round() or self.walked_backwards() or self.lost_the_path())

    # ---- End of an episode

    @end
    def walked_backwards(self) -> bool:
        return self.time > 3 and self.pace < -0.2

    @end
    def lost_the_path(self) -> bool:
        return abs(self.beside) > 1.5

    # ---- Measures

    @measure(0, 2, "m/s", goal=(0.6, None), name="Speed")
    def speed(self) -> float:
        """Average speed along the path"""
        return self.at * STEP / self.time if self.time else float("nan")

    @measure(0, 0.5, "m", goal=(None, 0.15), name="Distance from the path")
    def distance(self) -> float:
        """How far the middle of the pelvis is beside the path, on average. A walking person sways by 2 to 3 cm to each side"""
        return self.strayed / sum(self.standing) if sum(self.standing) else float("nan")

    @measure(0, 0.5, "m/s", goal=(None, 0.1), name="Difference from the wanted speed")
    def speed_difference(self) -> float:
        """On average"""
        return self.speed_off / sum(self.standing) if sum(self.standing) else float("nan")

    @measure(0, 60, "degrees", goal=(None, 8), name="Front turned away")
    def turned_away(self) -> float:
        """How far its front points away from the wanted direction, on average"""
        return self.astray / sum(self.standing) if sum(self.standing) else float("nan")

    def more_signals(self) -> dict[str, float]:
        return super().more_signals() | {"beside the path": float(self.beside), "wanted speed": float(self.wanted_speed), "wanted direction": self.front}
