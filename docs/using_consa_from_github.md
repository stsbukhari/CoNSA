# Using CoNSA from GitHub: a guide for students

This page takes you from nothing to running your own CoNSA experiment. You need no earlier
experience with git.

![CoNSA's layers](images/consa_layers.png)

## 1. Get access

The repository <https://github.com/stsbukhari/CoNSA> is **private** until the CoNSA article is
submitted. Two ways in:

* **With a GitHub account:** make a free account at github.com and send your username to your
  teacher, who adds you as a collaborator. Accept the e-mail invitation.
* **Without an account:** use the `CoNSA.zip` your teacher shares. Everything below works the
  same, except updating with `git pull`.

## 2. Get the code

With git (install it from git-scm.com; on Windows keep the default options):

```bash
git clone https://github.com/stsbukhari/CoNSA.git
cd CoNSA
```

Git asks you to sign in the first time. Use the browser window it opens, or a personal access
token (GitHub → Settings → Developer settings → Personal access tokens), not your password.

Without git: *Code → Download ZIP* on the repository page (needs access), or the zip from your
teacher. Unzip it and open a terminal in the folder that contains `pyproject.toml`.

## 3. Install

Python 3.10 to 3.13 (python.org; on Windows tick *Add python.exe to PATH*). In the CoNSA folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS, Linux
pip install -e ".[tutorials]"
python -m consa check
```

`check` should end with *CoNSA is ready*. No GPU, database or robot is needed. Optional extras:
`[neo4j]` for a large semantic network in Neo4j, and `[llm]` for the tiny language model
(PyTorch, about 2 GB).

## 4. Learn it

| Step | Where |
| --- | --- |
| See a whole robot mind once | `python -m consa demo` |
| Tutorials T0 to T10, from one codelet to the Bloom cycle with learning | `jupyter lab tutorials/` |
| Short runnable examples | `python examples/01_codelets_and_memories.py` ... `06_...` |
| The architecture, its parts and how information flows | [architecture](architecture.md), [information flow](information_flow.md), [reference architecture](reference_architecture.md) |
| Every term in plain words | [glossary](glossary.md) |
| The class demo (simulated UR5, Baxter, myBuddy with a person and voices) | [demo/README.md](../demo/README.md) |

## 5. Your own project

Keep your work **outside** `src/consa` so that updates never overwrite it:

```
CoNSA/
  src/consa/          the toolkit (do not edit for your project)
  my_project/         your codelets, worlds, experiments, results
```

Start from [`templates/experiment_template.py`](../templates/experiment_template.py), and follow the
[experiment guide](experiment_guide.md): one question, conditions that change one thing,
fixed seeds, a results CSV, an honest report.

With git, save your work in your own branch:

```bash
git checkout -b my-project        # once
git add my_project
git commit -m "First experiment"
```

## 6. Stay up to date

```bash
git checkout main
git pull                          # get the newest CoNSA
pip install -e ".[tutorials]"     # only if dependencies changed (see CHANGELOG.md)
python -m consa check
git checkout my-project
git merge main                    # bring the update into your branch
```

With the zip: download the new zip, unzip it next to the old one, and copy your `my_project` folder across.

## 7. When something does not work

1. Run `python -m consa check` and read its messages.
2. CoNSA's errors say what is wrong and usually what to do ("Did you mean ...?").
3. Search the [glossary](glossary.md) and the tutorial for that topic.
4. Ask your teacher, with the full error text, the command, and the output of `python -m consa check`.
   With access, open an *Issue* on GitHub.

## 8. Cite it

If you publish with CoNSA, cite it with `CITATION.cff` (GitHub's *Cite this repository* button). Also cite CST
(Paraense et al., 2016) and, for the Bloom cycle, Bukhari and Qazi (2021). Report your CoNSA
version (`python -m consa version`).
