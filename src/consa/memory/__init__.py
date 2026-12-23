"""Memory systems: episodic, procedural, working and spatial (semantic memory is in representation.semantic)."""
from consa.memory.episodic import EpisodicMemory, slot_match
from consa.memory.procedural import ProceduralMemory, skill, skill_idea
from consa.memory.spatial import SpatialMemory
from consa.memory.working import WorkingMemory

__all__ = ["EpisodicMemory", "slot_match", "ProceduralMemory", "skill", "skill_idea", "WorkingMemory",
           "SpatialMemory"]
