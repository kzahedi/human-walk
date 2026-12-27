"""A humanoid robot of 1.75 m and 72 kg with 31 joints learns to walk like a person: heel first, with bending knees and swinging arms."""

import json
from math import cos, exp, hypot, pi, radians, sin
from pathlib import Path

import numpy as np

from polar.api import Channel, Setting
from polar.task import Clock, Foot, Highlight, Rate, Task, Video, end, measure, observation, reward

SIDES = ("left", "right")
SOLE = np.array([-0.125, 0.125])  # m, heel and toes from the middle of a foot
SOFT = 0.15  # m/s, a foot that comes down as slowly as this lands softly
GAZE_DOWN = 5.0  # degrees, people look at the ground some metres ahead
STANDS = 0.62  # share of a stride for which a foot stands in a walking person
# How the joints of a walking person move, in degrees, from one landing of the heel to the next: moment of the stride in
# percent, and angle. Typical curves as in textbooks on gait (Winter; Perry and Burnfield), rounded. The hip counts from a
# thigh that hangs straight down.
CURVES = {
    "hip": ((0, 24), (10, 19), (20, 9), (30, 0), (40, -9), (50, -14), (60, -5), (70, 13), (80, 25), (90, 27)),
    "knee": ((0, 5), (7, 14), (15, 18), (22, 15), (30, 9), (40, 5), (50, 12), (60, 36), (72, 61), (82, 45), (91, 15), (96, 6)),
    "ankle": ((0, 0), (6, -6), (13, -1), (25, 5), (40, 10), (48, 9), (55, 0), (63, -17), (71, -9), (80, 0), (90, 1)),
}
PEOPLE = json.loads((Path(__file__).parent / "people.json").read_text(encoding="utf-8"))  # the same, measured at seven speeds, and the pelvis
# How pelvis and chest of a walking person move over a stride: how far to each side in degrees, and at which moment furthest to
# the left (turn: right side in front; list: left side higher). When the left heel lands, the left side of the pelvis is in front
# but the right shoulder, like the right arm; then the pelvis sinks on the side of the leg that swings. The turns are from
# Huthwelker et al. 2023 (201 people at 5 km/h), rounded; the list is a typical value as in textbooks.
TRUNK = {"pelvis turn": (3.5, 0.6), "pelvis list": (3.5, 0.15), "chest turn": (7.0, 0.98)}
# What the policy moves: name, motor, how many degrees an action of 1 is, and whether it changes its sign in a mirror
MOVES = (
    ("waist roll", "waist 1", 12, True), ("waist pitch", "waist 2", 15, False), ("waist yaw", "waist 3", 20, True),
    *((f"{s} {name}", f"{s} {motor}", most, turns) for s in SIDES for name, motor, most, turns in (
        ("hip pitch", "hip forward", 45, False), ("hip yaw", "hip side 1", 15, True), ("hip roll", "hip side 2", 15, True), ("knee", "knee", 65, False),
        ("ankle roll", "ankle 1", 15, True), ("ankle pitch", "ankle 2", 30, False),
        ("shoulder pitch", "shoulder forward", 40, False), ("shoulder roll", "shoulder side 2", 20, True), ("elbow", "elbow", 50, False))),
)

# Where the joints are for an action of 0, in degrees: a little bent, soles level, and it stands like that by itself. Upright, with everything stretched, half of
# the actions of knee and elbow would press against the end of the joint, where nothing moves and nothing is learned.
REST = {"hip pitch": -12, "knee": 22, "ankle pitch": -10, "elbow": -30}
STAND = {"hip pitch": -5, "knee": 9, "ankle pitch": -4, "elbow": -15}  # how a person stands who waits, in degrees


def spread(values: list) -> float:
    """From the lowest to the highest value, without the outer hundredths; the average if there are several columns."""
    return float(np.mean(np.subtract(*np.percentile(np.array(values), (99, 1), 0)))) if len(values) > 50 else float("nan")


class Humanoid(Task):
    """A humanoid with 31 joints walks straight on. It begins standing, with a network that knows nothing or that has copied a starting gait, and shall walk as a person does without falling."""

    name = "Humanoid walks"
    robot = "humanoid.json"
    video = Video("to walk", tuple(Foot(f"{s} foot", f"contact {s} foot") for s in SIDES),
                  (Highlight("Speed", "speed", "{:.1f} m/s", seconds=5), Highlight("Step length", "length of a step", "{:.0f} cm", 100, seconds=5)))
    discount = 0.99
    solver_iterations = 50  # half of its file, to learn faster. Tests and videos use all
    settings = (
        Setting("seconds", "number", 20, "Longest time of an episode", 3, 120, unit="s", live=False),
        Setting("rhythm", "number", 1.1, "Time for one stride, that is two steps, at 1.3 m/s. The clock it sees, the starting gait and the reward for the rhythm follow it. People take 1 to 1.2 s", 0.5, 4, unit="s", live=False),
        Setting("top_speed", "number", 1.3, "Up to this speed the reward for walking forward rises. People like to walk at 1.3 m/s", 0.1, 4, unit="m/s", live=False),
        Setting("stiffness", "number", 5.0, "How hard a joint is pulled to where the policy wants it: at 5 it uses its full torque from 1/5 rad, that is 11 degrees, on. Small values let it give way like a leg that is not tense", 0.5, 10, unit="1/rad", live=False),
        Setting("smoothing", "number", 0.03, "The wanted places follow the policy within about this time, so that quick random changes, which learning needs, do not make the robot tremble", 0, 0.5, unit="s", live=False),
        Setting("start_noise", "number", 2.0, "How different the starts are: a random change of all joints before it sets off", 0, 20, unit="degrees", live=False),
        Setting("bent", "number", 1.0, "How much hips, knees, ankles and elbows are bent if the policy commands nothing. 0: all stretched, then knees and elbows easily stay at the end of their range", 0, 2, live=False),
        Setting("hip_turn", "number", 35.0, "How far the policy can turn a leg inwards or outwards. A robot that walks through curves needs more than 15", 5, 60, unit="degrees", live=False),
        Setting("toes_out", "number", 6.0, "How far the feet shall point outwards. In a walking person 5 to 10", -30, 30, unit="degrees", live=False),
        Setting("curves", "choice", "measured", "What the legs and the pelvis are compared with. measured: the averages of 42 people at the speed that it shall walk now; strolling people hardly bend the knee after landing. textbook: one curve for a usual walk, only made smaller for less speed", choices=("measured", "textbook"), live=False),
        Setting("likeness", "number", 12.5, "How strictly the legs are compared with those of a person: the reward falls to 0.4 if hips, knees and ankles are this many degrees off on average. 12.5 is good to begin with; a robot that walks already gets closer to a person with 7", 2, 40, unit="degrees", live=False),
        Setting("arms_back", "number", 7.0, "How much further the upper arms swing back than forward: the middle of the swing is this far behind the body. In a walking person about 7", -30, 30, unit="degrees", live=False),
        Setting("waist_free", "number", 12.0, "How far the chest may turn against the pelvis before it costs. In a walking person about 11", 0, 40, unit="degrees", live=False),
        Setting("looking", "number", 1.0, "How much the head looks where the way leads, as people do, who turn it into a curve before the body, and stays calm while the chest turns below it. This is a rule, not learned. 0: the neck is held still", 0, 1, live=False),
        Setting("neck_ahead", "number", 0.05, "The neck answers to where the chest will be after this time, not to where it is. The motors need about that long, so with 0 the head comes too late and shakes more than the chest", 0, 0.2, unit="s", live=False),
    )
    observe = ("sensor waist *", *(f"sensor {s} {j}*" for s in SIDES for j in ("hip", "knee", "ankle", "shoulder", "elbow")),
               Rate("sensor waist *", 200), *(Rate(f"sensor {s} {j}*", 400) for s in SIDES for j in ("hip", "knee", "ankle", "shoulder", "elbow")), "contact *", Clock("rhythm"))
    actions = tuple(Channel(name, -most, most, "degrees") for name, _, most, _ in MOVES)
    mirrored = (*(name for name, _, _, turns in MOVES if turns), "tilt sideways", "turned", "speed sideways", "turning sideways", "turning round",
                *(f"{speed}{j}" for speed in ("", "speed ") for j in ("waist 1", "waist 3", *(f"{s} {j}" for s in SIDES for j in ("hip side 1", "hip side 2", "ankle 1", "shoulder side 1", "shoulder side 2")))))
    ahead = (1.0, 0.0)

    def build(self, robot: dict) -> None:
        xyz = {"x": True, "y": True, "z": True}
        for s in SIDES:  # only for the reward and the measures; the policy does not see them
            robot["sensors"] += [{"#tag": "position", "name": f"place {s}", "object_name": f"{s} foot", "coordinates": xyz}, {"#tag": "orientation", "name": f"turn {s}", "object_name": f"{s} foot", "coordinates": xyz}]
        next(s for s in robot["sensors"] if s["name"] == "velocity pelvis")["global"] = True  # along the axes of the world. Otherwise they turn with the robot, and after a curve forward would count as sideways
        robot["sensors"].append({"#tag": "orientation", "name": "turn torso", "object_name": "torso", "coordinates": xyz})

    def prepare(self) -> None:
        names = [v.name for v in self._motor_values]
        self._moved = np.array([names.index(m) for _, m, _, _ in MOVES])
        self._most = np.array([self.hip_turn if n.endswith("hip yaw") else m for n, _, m, _ in MOVES], float)
        self._rest = self.bent * np.array([REST.get(n.removeprefix("left ").removeprefix("right "), 0) for n, *_ in MOVES], float)
        self._joints = np.array([self.find(f"sensor {n}")[0] for n in names])
        v = [self._sensor_values[i] for i in self._joints]
        self._degrees = np.array([(x.real_high - x.real_low) / (x.high - x.low) for x in v])
        self._place, self._tilt = self.find("position pelvis *"), self.find("orientation pelvis *")
        self._speed, self._turning = self.find("velocity pelvis *"), self.find("turning pelvis *")
        self._contact = np.array([self.find(f"contact {s} foot")[0] for s in SIDES])
        self._feet = np.array([self.find(f"place {s} *") for s in SIDES])
        self._soles = np.array([self.find(f"turn {s} *") for s in SIDES])
        self._torso = self.find("turn torso *")
        self._body = np.concatenate([self._tilt, self._torso])
        self._neck = np.array([names.index(n) for n in ("neck 1", "neck 2")])  # nodding, turning
        self._share = 1 - exp(-1 / (self.steps_per_second * self.smoothing)) if self.smoothing > 0 else 1.0
        self.prepare_curves()

    def prepare_curves(self) -> None:
        self._order = {name: i for i, (name, *_) in enumerate(MOVES)}
        self._stands = np.array([STAND.get(n.removeprefix("left ").removeprefix("right "), 0) for n, *_ in MOVES], float)
        self._like = np.array([[self._order[f"{s} {j}"] for j in ("hip pitch", "knee", "ankle pitch")] for s in SIDES])
        self._arms = np.array([[self._order[f"{s} {j}"] for s in SIDES] for j in ("shoulder pitch", "shoulder roll", "elbow")])
        t = np.arange(200) / 2
        phase = np.arange(50) / 50
        self._people = np.stack([[np.interp(t / 100, phase, row, period=1) for row in PEOPLE[c]] for c in ("hip", "knee", "ankle", "pelvis turn", "pelvis list")], 2)  # speed, moment, curve
        self._person = np.stack([np.interp(t, *np.array(c + ((100 + c[0][0], c[0][1]),), float).T) for c in CURVES.values()], 1)

    # ---- The body and its motors

    def stride(self) -> tuple[float, float, float]:
        """How a person walks now: time for one stride in s, and how large the movements of the hips and of knees and ankles are, compared with the curves."""
        return self.rhythm, 1.0, 1.0

    def walks(self) -> float:
        """1 while it shall walk, 0 while it shall stand, and between them on the way from one to the other."""
        return 1.0

    def brisk(self) -> float:
        """How fast it shall walk, compared with a usual walk. The slower, the less the chest turns."""
        return 1.0

    def told_speed(self) -> float:
        """How fast it shall walk now, in m/s."""
        return self.top_speed

    def people(self, moment: float) -> np.ndarray:
        """What people do on average at this speed and moment of the stride (0 to 1): hip, knee, ankle, turn and list of the pelvis, in degrees."""
        speeds = PEOPLE["speeds"]
        k = (min(max(self.told_speed(), speeds[0]), speeds[-1]) - speeds[0]) / (speeds[1] - speeds[0])
        low, at = min(int(k), len(speeds) - 2), round(moment % 1 * 200) % 200
        return self._people[low, at] + (k - low) * (self._people[low + 1, at] - self._people[low, at])

    def trunk(self) -> np.ndarray:
        """Where a walking person would have pelvis and chest now, in degrees: turn and list of the pelvis, turn of the chest."""
        p, wide = self.turn(self.rhythm), self.stride()[1]
        out = np.array([most * k * cos(2 * pi * (p - at)) for (most, at), k in zip(TRUNK.values(), (wide, wide, self.brisk()))])
        if self.curves == "measured":
            out[:2] = self.people(p)[3:]
        return self.walks() * out

    def person(self, later: float = 0.0) -> np.ndarray:
        """Where a walking person would have the joints that the policy moves, in degrees. The left heel lands at the start of the round."""
        out, p = np.zeros(len(MOVES)), self.turn(self.rhythm) + later / self.rhythm
        _, wide, bent = self.stride()
        for i, legs in enumerate(self._like):
            hip, knee, ankle = self.people(p + 0.5 * i)[:3] if self.curves == "measured" else self._person[round((p + 0.5 * i) % 1 * 200) % 200] * (wide, bent, bent)
            out[legs] = -hip, knee, -ankle  # a pitch grows when the front goes down
            other = self._person[round((p + 0.5 * i + 0.5) % 1 * 200) % 200, 0] * wide
            swing = -0.8 * (other - 6)  # the arm swings with the leg of the other side
            out[self._order[f"{SIDES[i]} shoulder pitch"]] = swing + self.arms_back
            out[self._order[f"{SIDES[i]} elbow"]] = -25 + 0.5 * swing  # and bends more in front of the body
        share = self.walks()
        return out if share == 1 else share * out + (1 - share) * self._stands

    def _pull(self, places: np.ndarray) -> np.ndarray:
        """The torques that pull all joints to these places, as shares of the full torque."""
        return np.clip(np.radians(places - self.sensors[self._joints] * self._degrees) * self.stiffness, -1, 1)

    def command(self, action: np.ndarray) -> np.ndarray:
        self.wanted = self.wanted + self._share * (self._rest + action * self._most - self.wanted)
        self._all[self._moved] = self.wanted
        if self.looking:
            self._all[self._neck] = self.looking * self.neck()
        return self._pull(self._all)

    def gaze(self) -> float:
        """Where it looks, in degrees of the world. Here straight on, along x."""
        return 0.0

    def neck(self) -> np.ndarray:
        """How far the neck nods and turns so that the head is level, a little lowered, and points to where it looks, whatever the chest does."""
        self.looks += 0.08 * ((self.gaze() - self.looks + 180) % 360 - 180)  # within about a quarter of a second
        bows, turns = (self.neck_ahead * self.speeds[4:6]).tolist()  # how far the chest will have moved
        turn = (self.looks - float(self.sensors[self._torso[2]]) + 180) % 360 - 180 - turns
        return np.array([min(20.0, max(-20.0, GAZE_DOWN - self.bow - bows)), min(50.0, max(-50.0, turn))])

    def explain_commands(self) -> list[str]:
        return [f"Smoothing. For each action a wanted place is kept, in degrees from the upright stand: wanted = wanted + {self._share:.6g} * (rest + action * most - wanted), with most = {dict((n, float(m)) for (n, *_), m in zip(MOVES, self._most))} and rest = {dict((n, float(r)) for (n, *_), r in zip(MOVES, self._rest) if r)}, all others 0. It begins at rest.",
                f"Torque. Each motor gets min(1, max(-1, {self.stiffness:g} * (wanted - angle) in radians)) of its full torque. The joints that the policy does not move ({'' if self.looking else 'neck, '}wrists, turn of the upper arms) are held at 0 in the same way.",
                *([f"Head. The neck follows a rule: it keeps the head level, {GAZE_DOWN:g} degrees lowered, and turns it to where the way leads, {self.looking:g} times. It answers to where the chest will be in {self.neck_ahead:g} s, if that goes on turning as fast as now."] if self.looking else []),
                "Damping, inside of the motor: friction 2 in the robot file."]

    def begin(self) -> None:
        self.phase = self.rng.random()
        self._all = np.zeros(len(self._motor_values))
        start = np.zeros(len(self._all))
        start[self._moved] = self._rest + self.rng.normal(0, self.start_noise, len(MOVES))
        for _ in range(15):
            self.drive(self._pull(start))
        self.wanted = start[self._moved]
        self.x0, self.y0 = self.sensors[self._place[:2]]
        self.pace = self.aside = self.looks = 0.0
        self.angles = self.sensors[self._joints] * self._degrees
        self.moved = np.zeros(len(self._all))
        self.stood = [True, True]
        self.landings: list[tuple] = []  # foot, time, place and the direction of walking
        self.standing = [0, 0, 0]  # steps with no, one and both feet on the ground
        self.slid = self.gone = self.effort_sum = self.far = 0.0
        self.high = [0.0, 0.0]
        self.sinks = [0.0, 0.0]  # how fast the lowest edge of each foot came down in the last step, in m/s
        self.hits = 0.0  # how hard the feet that landed in this step came down
        self.landed: list[float] = []  # the speeds of all landings
        self.lifts: list[float] = []
        self.leans: list[float] = []  # of the upper body, sideways, in degrees
        self.swings: list[list[float]] = []  # of both shoulders, in degrees
        self.turns: list[tuple] = []  # of pelvis and chest: what they do in time with a person, see `in_time`
        self.pointing: list[float] = []  # of standing feet, outwards, in degrees
        self.widths: list[float] = []  # of the steps, in m
        self._read(first=True)
        self.body = self.sensors[self._body]  # roll, nod and turn of the pelvis, then of the chest, in degrees
        self.speeds, self.calm = np.zeros(6), np.zeros(6)  # how fast these change, in degrees/s, and the slow part of it
        self.shaken = self.walked = 0.0  # and for how many seconds it has walked since it stood

    def _read(self, first: bool = False) -> None:
        s = self.sensors
        self.x, self.y, self.z = s[self._place]
        self.roll, self.pitch, self.yaw = s[self._tilt]
        self.vx, self.vy, self.vz = s[self._speed]
        self.lean, self.bow = s[self._torso[:2]].tolist()
        feet, down = s[self._feet], (s[self._contact] > 0.5).tolist()
        self.down = down
        tilt = np.abs(np.radians(s[self._soles][:, :2]))
        self.bottom = np.maximum(0.0, feet[:, 2] - 0.025 * np.cos(tilt[:, 1]) - 0.125 * np.sin(tilt[:, 1]) - 0.0475 * np.sin(tilt[:, 0]))  # the lowest edge of the sole
        # A foot that rolls over its heel or toes stands still at that edge, while its middle moves. So the lower edge counts.
        pitch, yaw = np.radians(s[self._soles][:, 1:]).T
        reach = SOLE[None] * np.cos(pitch)[:, None] - 0.025 * np.sin(pitch)[:, None]  # of heel and toes, forward from the middle
        edges = feet[:, None, :2] + reach[..., None] * np.stack([np.cos(yaw), np.sin(yaw)], 1)[:, None]
        lower = (pitch > 0).astype(int)  # a pitch grows when the toes go down
        if first:
            self.edges = edges
        self.slide = np.hypot(*(edges - self.edges)[(0, 1), lower].T) * self.steps_per_second  # m/s
        self.feet, self.edges = feet, edges
        self.aim()

    def aim(self) -> None:
        """Where it shall go now: `to`, a direction of length 1, and `off`, how far its front is turned away from where it shall point, in degrees. Here straight on, along x."""
        self.to, self.off = (1.0, 0.0), self.yaw

    def way_ahead(self, far: float) -> float:
        """Where the way leads, in degrees, so many metres in front of the robot. Here straight on, along x."""
        return 0.0

    def look_at_the_feet(self) -> None:
        """How far each foot points outwards from the way at its own place, in degrees, and how far the left one is to the left of the right one, in m. In a curve the way ahead has turned already, so the foot that lands in front shall point into the curve."""
        here = radians(self.way_ahead(0.0))
        c, s = cos(here), sin(here)
        x, y = (self.feet[:, :2] - (self.x, self.y)).T
        yaw = self.sensors[self._soles[:, 2]].tolist()
        left, right = ((yaw[i] - self.way_ahead(float(x[i] * c + y[i] * s)) + 180) % 360 - 180 for i in (0, 1))
        self.outwards = left, -right
        across = y * c - x * s
        self.apart = float(across[0] - across[1])

    def feel_the_landing(self, before: np.ndarray, were_down: list) -> None:
        """How fast a foot came down that lands now. In the step in which it lands the ground stops it already, so the one before counts as well."""
        now = ((before - self.bottom) * self.steps_per_second).tolist()
        hits = [max(a, b) for a, b, down, was in zip(now, self.sinks, self.down, were_down) if down and not was]
        self.sinks, self.hits = now, sum(min(1.0, max(0.0, v - SOFT) / 0.6) for v in hits)
        if self.time > 2:
            self.landed += hits

    def feel_the_shaking(self) -> None:
        """How fast pelvis and chest turn to and fro, on average in degrees/s, without the slow part: that is the walk itself, with about one stride and two steps a second."""
        body = self.sensors[self._body]
        self.speeds = ((body - self.body + 180) % 360 - 180) * self.steps_per_second
        self.body = body
        self.calm = self.calm + (1 - exp(-2 * pi * 3 / self.steps_per_second)) * (self.speeds - self.calm)  # slow: below about 3 Hz
        self.shaken = float(np.abs(self.speeds - self.calm).mean())
        self.walked = self.walked + 1 / self.steps_per_second if self.walks() > 0.5 else 0.0

    def after_step(self) -> None:
        before, were_down = self.bottom, self.down
        self._read()
        self.feel_the_landing(before, were_down)
        self.feel_the_shaking()
        angles = self.sensors[self._joints] * self._degrees
        moved = angles - self.angles
        self.jerk = float(np.abs(moved - self.moved)[self._moved].mean()) * self.steps_per_second  # degrees per second
        self.angles, self.moved = angles, moved
        self.unlike = float(np.sqrt(np.mean((angles[self._moved][self._like] - self.person()[self._like]) ** 2)))  # degrees
        arms = angles[self._moved][self._arms]
        self.arms_off = np.sqrt(np.mean((arms - self.person()[self._arms]) ** 2, 1)).tolist()  # degrees, for swing, spread and elbow
        self.trunk_now = np.array([self.off, self.roll, self.off + (self.sensors[self._torso[2]] - self.yaw + 180) % 360 - 180])
        c, s = self.to
        self.along, across = self.vx * c + self.vy * s, self.vy * c - self.vx * s
        self.pace += 0.04 * (self.along - self.pace)  # about half a second
        self.aside += 0.04 * (across - self.aside)
        self.effort_now = float(np.mean(self.commands[self._moved] ** 2))
        self.look_at_the_feet()
        if self.time > 2:
            self.standing[sum(self.down)] += 1
            self.far += self.unlike
            self.leans.append(self.lean)
            if self.walks() > 0.9:
                p = self.turn(self.rhythm)
                self.turns.append(tuple(2 * v * cos(2 * pi * (p - at)) for v, (_, at) in zip(self.trunk_now.tolist(), TRUNK.values())))
            self.pointing += [o for o, d in zip(self.outwards, self.down) if d]
            self.swings.append(arms[0].tolist())
            self.gone += hypot(self.vx, self.vy) / self.steps_per_second
            self.slid += sum(v for v, d in zip(self.slide.tolist(), self.down) if d) / self.steps_per_second
        for i in (0, 1):
            self.high[i] = max(self.high[i], float(self.bottom[i]))
            if self.down[i] and not self.stood[i] and self.high[i] > 0.01:  # a foot that only trembles does not step
                if self.time > 2:
                    self.landings.append((i, self.time, float(self.feet[i, 0]), float(self.feet[i, 1]), self.to))
                    self.lifts.append(self.high[i])
                    self.widths.append(self.apart)
                self.high[i] = 0.0
            self.stood[i] = self.down[i]

    # ---- What it feels besides joints, feet and clock

    @observation(-30, 30, "degrees")
    def tilt_forward(self) -> float:
        return self.pitch

    @observation(-30, 30, "degrees")
    def tilt_sideways(self) -> float:
        return self.roll

    @observation(-60, 60, "degrees")
    def turned(self) -> float:
        return self.off

    @observation(-2, 2, "m/s")
    def speed_forward(self) -> float:
        a = radians(self.yaw)
        return self.vx * cos(a) + self.vy * sin(a)

    @observation(-1, 1, "m/s")
    def speed_sideways(self) -> float:
        a = radians(self.yaw)
        return self.vy * cos(a) - self.vx * sin(a)

    @observation(-1, 1, "m/s")
    def speed_upwards(self) -> float:
        return self.vz

    @observation(-3, 3, "rad/s")
    def turning_sideways(self) -> float:
        return self.sensors[self._turning[0]]

    @observation(-3, 3, "rad/s")
    def turning_forward(self) -> float:
        return self.sensors[self._turning[1]]

    @observation(-3, 3, "rad/s")
    def turning_round(self) -> float:
        return self.sensors[self._turning[2]]

    @observation(0.7, 1.1, "m")
    def height(self) -> float:
        return self.z

    # ---- Reward: every part is about 0 to 1 in each step, those with a negative weight are costs

    @reward(2.5)
    def forward(self) -> float:
        """Speed straight on, 1 at the top speed. Faster brings nothing more, and from a quarter above it less again. Backwards is below 0."""
        v = self.along / self.top_speed
        return max(-1.0, min(1.0, v) - max(0.0, v - 1.25))

    @reward(2.0)
    def like_a_person(self) -> float:
        """How close hips, knees and ankles are to those of a walking person at this moment of the stride: 1 for the same, 0.4 if they are as many degrees off on average as the setting "likeness" says."""
        return exp(-((self.unlike / self.likeness) ** 2))

    @reward(1.5)
    def swinging_arms(self) -> float:
        """How close shoulders and elbows are to those of a walking person, whose arm swings forward with the leg of the other side: 1 for the same. Arms that hang still and straight bring nothing."""
        swing, spread, elbow = self.arms_off
        return max(-1.0, 1 - 0.5 * swing / 11 - 0.2 * spread / 8 - 0.3 * elbow / 25)

    @reward(0.8)
    def loose_body(self) -> float:
        """How close pelvis and chest are to those of a walking person: the chest turns with the arms, against the pelvis, and the pelvis sinks a little on the side of the leg that swings. 1 for the same, about 0 for a stiff body, below 0 if it turns the wrong way. Nothing while it stands."""
        usual = [0.64 * most for most, _ in TRUNK.values()]  # the average of a swing, without its sign
        return self.walks() * float(1 - np.mean(np.abs(self.trunk_now - self.trunk()) / usual))

    @reward(0.6)
    def rhythm_of_steps(self) -> float:
        """Whether the feet stand and swing in time with the clock, one after the other. Standing on both all the time brings nothing, unless it shall stand."""
        p, right = self.turn(self.rhythm), 0.0
        if self.walks() < 0.5:
            return float(all(self.down))
        for i in (0, 1):
            right += self.down[i] == ((p + 0.5 * i) % 1 < STANDS)
        return (right / 2 - STANDS) / (1 - STANDS)

    @reward(0.5)
    def upright(self) -> float:
        """Body level and at its usual height."""
        return max(0.0, 1 - abs(self.z - 1.0) / 0.2) * max(0.0, 1 - hypot(self.pitch, self.roll) / 30)

    @reward(-0.8)
    def sliding_feet(self) -> float:
        """How fast standing feet slide: 1 at half a metre per second."""
        return min(1.0, sum(v for v, d in zip(self.slide.tolist(), self.down) if d) / 0.5)

    @reward(-1.0)
    def shuffling(self) -> float:
        """A foot that moves along close to the ground: 1 for a sole that touches it at 1 m/s or more, 0 from 1.5 cm up. People lift the toes just that much; without this cost, a robot that strolls saves the effort and scuffs."""
        return min(1.0, sum(min(1.0, v) * max(0.0, 1 - h / 0.015) for v, h in zip(self.slide.tolist(), self.bottom.tolist())))

    @reward(-1.0)
    def feet_turned_away(self) -> float:
        """How far the feet point away from the way, or from a little outwards (toes_out), in a curve from the way at the place of the foot: 1 at 30 degrees. Without it, a robot whose legs can turn walks with its toes inwards. A cost, because a reward for straight feet is also paid for standing still, and then the robot hops with its feet side by side."""
        return sum(min(1.0, abs(o - self.toes_out) / 30) for o in self.outwards) / 2

    @reward(-6.0)
    def hard_landing(self) -> float:
        """How hard a foot hits the ground, only in the step in which it lands: 0 up to 0.15 m/s, 1 at 0.75. The weight is large because this is one step of about 28."""
        return self.hits

    @reward(-0.6)
    def feet_apart(self) -> float:
        """How much more than 20 cm the feet are apart sideways, or less than 10, from middle to middle: 1 at 20 cm too much."""
        return min(1.0, max(0.0, abs(self.apart - 0.15) - 0.05) / 0.2)

    @reward(-1.0)
    def jumping(self) -> float:
        """1 while no foot is on the ground. A walking person always has one there."""
        return float(not any(self.down))

    @reward(-0.5)
    def off_course(self) -> float:
        """Turned away from straight on, or drifting sideways."""
        return min(1.0, abs(self.off) / 30) / 2 + min(1.0, abs(self.aside) / 0.3 + abs(self.y - self.y0) / 2) / 2

    @reward(-0.3)
    def rocking_body(self) -> float:
        """How fast the body turns and moves up and down."""
        return min(1.0, float(np.abs(self.sensors[self._turning]).sum()) / 6 + abs(self.vz) / 1.5)

    @reward(-0.8)
    def swaying_upper_body(self) -> float:
        """How far the chest leans to the side, or forward and back: 1 at 12 degrees to the side. In a walking person it stays within about 3."""
        return min(1.0, abs(self.lean) / 12 + abs(self.bow - 2) / 40)

    @reward(-3.0)
    def shaking_body(self) -> float:
        """How fast pelvis and chest shake, without the slow turning that belongs to walking: 1 at 30 degrees per second. The legs are left out, since the knees and ankles of people move just as quickly at landing and push-off. Who sets off must be able to catch the body quickly, so then it costs nothing at first and all of it after 3 seconds."""
        return min(1.0, self.shaken / 30) * (min(1.0, self.walked / 3) if self.walked else 1.0)

    @reward(-0.8)
    def tipping_pelvis(self) -> float:
        """How far the pelvis tips forward or back: free up to 2 degrees, 1 at 10. In a walking person it stays within about 1 degree of its usual place at every speed; without this cost, a robot that strolls throws its pelvis back in each step to bring the leg forward."""
        return min(1.0, max(0.0, abs(self.pitch) - 2) / 8)

    @reward(-0.6)
    def nodding_chest(self) -> float:
        """How far the chest bows forward or back: free from 0 to 4 degrees forward, 1 at 8 degrees more. A person carries the chest calmly over the pelvis; without this cost the robot throws it forward in each step as soon as the pelvis has to stay level."""
        return min(1.0, max(0.0, abs(self.bow - 2) - 2) / 8)

    @reward(-0.6)
    def twisting_waist(self) -> float:
        """How far the chest is turned against the pelvis beyond what is free (waist_free): 1 at 15 degrees more."""
        return min(1.0, max(0.0, abs(float(self.angles[self._moved[self._order["waist yaw"]]])) - self.waist_free) / 15)

    @reward(-0.8)
    def straight_elbows(self) -> float:
        """How much less than 15 degrees the elbows are bent: 1 for stretched arms. A person's are always bent a little; a robot that swings its arms from the shoulder likes to press them against the end of the joint."""
        return float(np.mean([min(1.0, max(0.0, 15 + a) / 15) for a in self.angles[self._moved[self._arms[2]]]]))

    @reward(-1.0)
    def effort(self) -> float:
        """The torques, squared, as shares of what each joint can do."""
        return min(1.0, self.effort_now)

    @reward(-0.3)
    def jerky_joints(self) -> float:
        """Sudden changes of the speed of the joints."""
        return min(1.0, self.jerk / 150)

    @reward(-30)
    def failed(self) -> float:
        """1 in the step in which it falls, turns round or walks backwards."""
        return float(self.fell() or self.turned_round() or self.walked_backwards())

    # ---- End of an episode

    @end
    def fell(self) -> bool:
        return self.z < 0.75 or abs(self.pitch) > 45 or abs(self.roll) > 45

    @end
    def turned_round(self) -> bool:
        return abs(self.off) > 60

    @end
    def walked_backwards(self) -> bool:
        return self.x - self.x0 < -0.5

    # ---- Measures, with the values of a walking person or our own goals

    @measure(0, 20, "s", name="Time walked")
    def time_walked(self) -> float:
        """How long the episode took"""
        return self.time

    @measure(0, 2, "m/s", goal=(0.9, None), name="Speed")
    def speed(self) -> float:
        """Average speed straight on, from the start"""
        return (self.x - self.x0) / self.time if self.time else float("nan")

    @measure(0, 1, "m", goal=(0.45, None), name="Step length")
    def step_length(self) -> float:
        """How far one foot lands in front of the other. In people about 0.4 of their height, here 0.7 m."""
        steps = [(b[2] - a[2]) * b[4][0] + (b[3] - a[3]) * b[4][1] for a, b in zip(self.landings, self.landings[1:]) if a[0] != b[0]]
        return float(np.mean(steps)) if steps else float("nan")

    @measure(0, 1, goal=(0.15, 0.35), name="Both feet on the ground")
    def both_feet(self) -> float:
        """Share of the time. In a walking person about a quarter, in a running one 0"""
        return self.standing[2] / sum(self.standing) if sum(self.standing) else float("nan")

    @measure(0, 0.2, "m", goal=(0.03, None), name="Lift of the feet")
    def lift_height(self) -> float:
        """How high the lowest edge of a sole comes in a step"""
        return float(np.mean(self.lifts)) if self.lifts else float("nan")

    @measure(-40, 40, "degrees", goal=(-5, 10), name="Feet point outwards")
    def feet_outwards(self) -> float:
        """How far standing feet point outwards from the way, on average. Below 0 the toes are turned inwards. In a walking person 5 to 10"""
        return float(np.mean(self.pointing)) if self.pointing else float("nan")

    @measure(0, 0.5, "m", goal=(0.05, 0.2), name="Step width")
    def step_width(self) -> float:
        """How far the feet are apart sideways when one lands, from middle to middle. In a walking person about 0.1. Below 0 they cross"""
        return float(np.mean(self.widths)) if self.widths else float("nan")

    @measure(0, 1, "m/s", goal=(None, 0.4), name="Speed of landing")
    def landing_speed(self) -> float:
        """How fast the lowest edge of a foot comes down when it meets the ground"""
        return float(np.mean(self.landed)) if self.landed else float("nan")

    @measure(0, 0.5, goal=(None, 0.1), name="Slipping")
    def slipping(self) -> float:
        """How far standing feet slide at the edge that is on the ground, compared with the way of the body"""
        return self.slid / self.gone if self.gone > 0.5 else float("nan")

    @measure(0, 40, "degrees", goal=(None, 10), name="Difference from a person")
    def difference(self) -> float:
        """How far hips, knees and ankles are from the curves of a walking person, on average"""
        return self.far / sum(self.standing) if sum(self.standing) else float("nan")

    @measure(0, 40, "degrees", goal=(None, 8), name="Swaying of the upper body")
    def swaying(self) -> float:
        """How far the chest leans from one side to the other. In a walking person about 5"""
        return spread(self.leans)

    @measure(0, 60, "degrees", goal=(20, None), name="Swing of the arms")
    def arm_swing(self) -> float:
        """How far the upper arms swing from back to front. In a walking person about 30"""
        return spread(self.swings)

    @measure(-20, 20, "degrees", goal=(3, 10), name="Chest turns with the arms")
    def chest_turn(self) -> float:
        """How far the chest turns to each side in time with a walking person, whose right shoulder comes forward with the left leg. In a person about 7, less if slow. 0: stiff. Below 0 it turns the wrong way"""
        return float(np.mean([t[2] for t in self.turns])) if self.turns else float("nan")

    @measure(-10, 10, "degrees", goal=(1, 6), name="Pelvis sinks on the free side")
    def pelvis_list(self) -> float:
        """How far the pelvis tips to each side in time with a walking person. In a person about 3 to 4. Below 0 it rises on the side of the leg that swings"""
        return float(np.mean([t[1] for t in self.turns])) if self.turns else float("nan")

    # ---- The starting gait

    def teacher(self) -> np.ndarray:
        """The movements of a walking person. Nobody balances: played to the robot alone, it falls after a few steps."""
        return np.clip((self.person(self.smoothing + 0.04) - self._rest) / self._most, -1, 1)

    def more_signals(self) -> dict[str, float]:
        out = {f"lowest edge {s} foot": float(b) for s, b in zip(SIDES, self.bottom)}  # m
        return out | {f"person {name}": float(a) for (name, *_), a in zip(MOVES, self.person())}
