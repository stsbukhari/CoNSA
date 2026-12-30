"""Week 2 · A pharmacy ontology read from a file, inside a CoNSA mind (Understand).

Run it:   python w02_pharmacy_ontology.py
The file has one line per fact: class, parent, slot, value. A class inherits every slot
it does not set itself. data/pharmacy.csv is made up; write your own file for another field.
"""
import csv
from pathlib import Path
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND
from consa.representation.ontology.ontology import Ontology
from consa.support import ask_choice, ask_text

HERE = Path(__file__).parent
MY_FILE = HERE / ask_text("Ontology file", "data/pharmacy.csv")

onto, slots = Ontology(), set()
for name, parent, slot, value in csv.reader(open(MY_FILE)):
    onto.cls(name, parent or None, **{slot: value})
    slots.add(slot)


class LookUp(ConsaCodelet):                # Understand: find the value, inherited if needed
    reads, writes = ("item", "slot"), ("value",)
    def proc(self):
        f = onto.frame(self.get("item"))
        self.put("value", f.slot(self.get("slot")))


m = bloom_mind(["item", "slot", "value"])
m.add(LookUp(m), UNDERSTAND)
classes = {c.lower(): c for c in onto.classes if c != onto.root.name}   # ask_choice compares in lower case
slot_names = {s.lower(): s for s in sorted(slots)}
m.write("item", classes[ask_choice("Which class?", list(classes), example=list(classes)[1])])
m.write("slot", slot_names[ask_choice("Which slot?", list(slot_names))])
m.cycle()
print(m.read("item"), "->", m.read("slot"), "=", m.read("value"))
print("ancestors:", onto.ancestors(m.read("item")))
