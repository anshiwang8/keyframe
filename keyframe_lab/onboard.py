"""A follower on a slower computer, in simulated time.

The computer on a drone is slower than the laptop everything here was measured on. `Onboard` runs a
follower as if every step took `slow` times as long: camera frames that arrive while it is busy are
skipped, and a result is known only when the work for it would have been done. Pictures and
detections are real, only the clock is simulated, so results do not depend on the machine. A
live follower's detector runs beside its steps, as on a computer with an accelerator. The time for
catching up keeps the next picture waiting, but not the detection that the same step asks for.

    computer = Onboard(Follower(seg), Cost(carry=3.4, call=27.0), slow=4)
    computer.start(frame, box)
    for t, frame in camera:                 # t in seconds
        known = computer.offer(frame, t)    # (Follow, time at which it is known), or None: busy
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cost:
    """Milliseconds on the reference computer."""

    carry: float  # a step without a detection
    call: float  # Follower: a step with one. LiveFollower: the detection in the background
    again: float = 0.0  # LiveFollower: more for every picture it has to catch up through


class SimWorker:
    """Takes the place of follow.Worker. A detection is computed at once but handed out only when
    the simulated time has come."""

    def __init__(self, seconds):
        self.seconds, self.now, self.job = seconds, 0.0, None

    def submit(self, f, *args):
        self.job = self.now + self.seconds, f(*args)

    def poll(self):
        if self.job is None or self.now < self.job[0]:
            return None
        (_, result), self.job = self.job, None
        return result

    def drop(self):
        self.job = None

    def close(self):
        pass


class Onboard:
    def __init__(self, follower, cost: Cost, slow=1.0):
        """follower: a Follower, or a LiveFollower, whose worker is replaced by a simulated one."""
        self.follower, self.slow = follower, slow
        times = cost.carry, cost.call, cost.again
        self.carry, self.call, self.again = (slow * ms / 1e3 for ms in times)
        self.live = hasattr(follower, "worker")
        if self.live:
            follower.worker.close()
            follower.worker = SimWorker(self.carry + self.call)  # it starts after the step
        self.free = 0.0  # when the computer can take the next frame

    def start(self, frame, box, t=0.0):
        """Select the person before take-off, so to speak: takes no simulated time."""
        self.free = self.last = t
        return self.follower.start(frame, box)

    def offer(self, frame, t, hint=None):
        """A camera frame taken at time t. hint: see Follower.step; it is the motion since the last
        frame that was taken on."""
        if t < self.free - 1e-9:
            return None
        if self.live:
            self.follower.worker.now = t
        out = self.follower.step(frame, hint=hint, dt=t - self.last)
        self.last = t
        if self.live:
            self.free = t + self.carry + self.again * self.follower.caught_up
        else:
            self.free = t + (self.call if out.called else self.carry)
        return out, self.free
