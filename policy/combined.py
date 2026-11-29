"""Select the controller from the requested manipulation before moving the arm."""
import re
from collections import OrderedDict
from threading import Lock

from rc_sdk.policy import Policy
from .posefit.offline_env import OfflineEnvAdapter
from .posefit_policy import PoseFitPolicy
from .route_words.instructions import canonical, parse_goals
from .router import RouterPolicy, family_of
from .stand148.policy import NataliePolicyV1


def select_route(text):
    # A negated alternative after the complete tray instruction is not another goal.
    primary = re.sub(r",\s*not through (?:the |a )?washer[.!]?\s*$", "", text, flags=re.I)
    if primary != text and (canonical(primary) or (None,))[0] == "stand":
        text = primary
    goals = parse_goals(text)
    family = family_of(goals)
    if (family not in ("stand", "stack") and len(goals) == 1 and goals[0]["seat"] == "tray"
            and goals[0]["shape"] in ("bolt", "washer") and not goals[0].get("on")
            and goals[0].get("pose") != "standing"):
        return "tray", text
    if family not in ("stand", "stack"):
        return "base", text
    normal = canonical(text)
    # Preserve relative positions and sizes in phrases the second parser reads.
    has_qualifiers = any(g.get("near") or g.get("size") or g.get("on_size") for g in goals)
    if normal and normal[0] == family and not has_qualifiers:
        text = normal[1]
    return family, text


class CombinedPolicy(Policy):
    def load(self):
        self.base = RouterPolicy()
        self.base.load()
        self.stand = NataliePolicyV1()
        self.stand.load()
        self.stack = PoseFitPolicy()
        self.stack.load()
        if self.stack._perc is None:
            raise FileNotFoundError("PoseFit segmentation weights are missing")
        self.sessions = OrderedDict()
        self.lock = Lock()

    def act(self, obs):
        ep, step = str(obs["episode_id"]), int(obs["step"])
        with self.lock:
            if ep not in self.sessions:
                if step:
                    raise ValueError("An episode must begin at step zero")
                if len(self.sessions) >= 8:
                    self.sessions.popitem(last=False)
                route, text = select_route(str(obs.get("instruction", "")))
                if route in ("stack", "tray"):
                    delegate = PoseFitPolicy()
                    delegate._perc = self.stack._perc
                    delegate._env = OfflineEnvAdapter()
                    delegate.ready = True
                else:
                    delegate = self.stand if route == "stand" else self.base
                self.sessions[ep] = delegate, text, {}
            self.sessions.move_to_end(ep)
            delegate, text, replies = self.sessions[ep]
            if step not in replies:
                replies[step] = delegate.act({**obs, "instruction": text})
            return replies[step]
