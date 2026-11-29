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


def stayed_at_home(answer):
    actions = answer.get("actions", ()) if answer.get("type") == "action_chunk" else [answer]
    return all(all(abs(delta) < 1e-6 for delta in action["values"]) for action in actions)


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

    def new_posefit(self):
        delegate = PoseFitPolicy()
        delegate._perc = self.stack._perc
        delegate._env = OfflineEnvAdapter()
        delegate.ready = True
        return delegate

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
                    delegate = self.new_posefit()
                else:
                    delegate = self.stand if route == "stand" else self.base
                self.sessions[ep] = delegate, text, {}
            self.sessions.move_to_end(ep)
            delegate, text, replies = self.sessions[ep]
            if step not in replies:
                packet = {**obs, "instruction": text}
                answer = delegate.act(packet)
                if delegate is self.base and step <= 5 and stayed_at_home(answer):
                    state = self.base.rc.episodes.get(ep)
                    bolt_then_nut = state and [(goal["shape"], goal["seat"]) for goal in state.goals] == [
                        ("bolt", "hole"), ("nut", "pocket")]
                    lookup_failed = bolt_then_nut and any("look failed (" in note for note in state.notes)
                    if lookup_failed and all(stayed_at_home(previous) for previous in replies.values()):
                        # All commands so far held the initial pose. PoseFit can take new
                        # camera views and locate the targets from a different angle.
                        delegate = self.new_posefit()
                        self.sessions[ep] = delegate, text, replies
                        answer = delegate.act(packet)
                replies[step] = answer
            return replies[step]
