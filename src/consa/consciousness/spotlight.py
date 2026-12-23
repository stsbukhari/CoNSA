"""Global workspace, after CST's SpotlightBroadcastController.

After a stage of the cognitive cycle, the codelets that ran compete for the
spotlight. The winner's output memories are broadcast: appended to the
``workspace`` memory object, which every codelet holds as a broadcast memory.

Policies (functions ``list[codelet] -> codelet | None``):

* :func:`max_activation` - CST's MAX policy: highest activation wins
  (ties go to the codelet added first).
* :func:`threshold_policy` - like MAX, but only above a minimum activation.
"""
from __future__ import annotations

from typing import Callable, Iterable


def max_activation(ran: Iterable):
    ran = list(ran)
    if not ran:
        return None
    best = ran[0]
    for c in ran[1:]:
        if c.activation > best.activation:
            best = c
    return best


def threshold_policy(minimum: float) -> Callable:
    def policy(ran):
        w = max_activation(ran)
        return w if w is not None and w.activation >= minimum else None
    return policy


class SpotlightBroadcastController:
    """Selects the winning codelet and broadcasts its outputs to the workspace."""

    def __init__(self, workspace_mo, policy: Callable = max_activation, keep: int | None = None):
        self.workspace = workspace_mo
        self.policy = policy
        self.keep = keep  # keep only the newest `keep` broadcasts (None = all)

    def contents(self) -> list:
        v = self.workspace.get_info()
        return [] if v in (None, "") else list(v)

    def compete(self, ran, stage: str | None = None):
        """Run the competition among the codelets that ran; return the winner."""
        winner = self.policy(list(ran))
        if winner is None:
            return None
        content = {o.get_name(): o.get_info() for o in winner.outputs}
        items = self.contents() + [dict(stage=stage, codelet=winner.name,
                                        activation=float(winner.activation), content=content)]
        if self.keep is not None:
            items = items[-self.keep:]
        self.workspace.set_info(items)
        return winner
