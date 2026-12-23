from consa.learning.gate import ExperienceBuffer, gated_update
from consa.learning.qlearning import QLearning, QLearningCodelet


def __getattr__(name):  # imported lazily: it uses the robotics package
    if name == "CountingLearner":
        from consa.learning.teaching import CountingLearner
        return CountingLearner
    raise AttributeError(name)


__all__ = ["ExperienceBuffer", "gated_update", "QLearning", "QLearningCodelet", "CountingLearner"]
