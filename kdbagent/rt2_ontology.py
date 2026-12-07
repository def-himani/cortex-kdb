"""Evidence-backed term seed for RT-2's overall evaluation."""

import re


_SEEN_TASKS = (
    "For the seen tasks category, we use the same suite of seen instructions as in RT-1 "
    "(Brohan et al., 2022), which include over 200 tasks in this evaluation: 36 for picking "
    "objects, 35 for knocking objects, 35 for placing things upright, 48 for moving objects, "
    "18 for opening and closing various drawers, and 36 for picking out of and placing objects "
    "into drawers."
)
_UNSEEN_TASKS = (
    "over 280 tasks that focus primarily on pick and placing skills in many diverse scenarios."
)
_UNSEEN_CATEGORIES = (
    "Figure 3 shows example generalization evaluations, which are split into unseen categories "
    "(objects, backgrounds and environments), and are additionally split into easy and hard cases."
)
_EMBODIMENT = (
    "Unless specified otherwise, we use a 7DoF mobile manipulator with the action space described "
    "in Sec. 3.2."
)


def rt2_ontology_spec(team: str) -> dict:
    """Build a team-namespaced SeedOntology spec extending the course robotics ontology."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", team):
        raise ValueError(f"Invalid team identifier: {team!r}")

    terms = [
        {
            "slug": "rt2-overall-evaluation",
            "kind": "benchmarks",
            "pref_label": "RT-2 Overall Evaluation",
            "alt_labels": ["RT-2 Overall Performance"],
            "scope": [
                {
                    "text": "RT-2 and its baselines are compared over approximately 6,000 evaluation trajectories.",
                    "quote": {
                        "paper": "rt2",
                        "page": 7,
                        "text": (
                            "We evaluate our approach and several baselines with about 6,000 "
                            "evaluation trajectories in a variety of conditions, which we describe "
                            "in the following sections."
                        ),
                    },
                },
                {
                    "text": "Table 4 reports the quantitative overall evaluation results.",
                    "quote": {
                        "paper": "rt2",
                        "page": 23,
                        "text": "Table 4 lists our quantitative overall evaluation results.",
                    },
                },
            ],
        },
        {
            "slug": "rt2-manipulation-tasks",
            "kind": "tasks",
            "pref_label": "RT-2 Manipulation Tasks",
            "broader": ["robotics/tasks/manipulation"],
            "scope": [
                {
                    "text": "The seen task evaluation includes picking, knocking, placing, moving and drawer tasks.",
                    "quote": {"paper": "rt2", "page": 7, "text": _SEEN_TASKS},
                },
                {
                    "text": "The unseen evaluation tasks focus primarily on pick-and-place skills.",
                    "quote": {"paper": "rt2", "page": 8, "text": _UNSEEN_TASKS},
                },
            ],
        },
        {
            "slug": "rt2-seen-instruction-suite",
            "kind": "benchmarks",
            "pref_label": "RT-2 Seen Instruction Suite",
            "alt_labels": ["Seen Tasks"],
            "broader": ["rt2-overall-evaluation"],
            "scope": [
                {
                    "text": "The RT-2 seen-task evaluation reuses the RT-1 suite of over 200 instructions.",
                    "quote": {"paper": "rt2", "page": 7, "text": _SEEN_TASKS},
                }
            ],
        },
    ]

    for category in ("Objects", "Backgrounds", "Environments"):
        for difficulty in ("Easy", "Hard"):
            label = f"Unseen {category} / {difficulty}"
            slug = f"rt2-unseen-{category.lower()}-{difficulty.lower()}"
            terms.append(
                {
                    "slug": slug,
                    "kind": "benchmarks",
                    "pref_label": label,
                    "broader": ["rt2-overall-evaluation"],
                    "scope": [
                        {
                            "text": (
                                f"{label} is a distinct stratum of the RT-2 unseen generalization "
                                "evaluation."
                            ),
                            "quote": {
                                "paper": "rt2",
                                "page": 8,
                                "text": _UNSEEN_CATEGORIES,
                            },
                        }
                    ],
                }
            )

    terms.append(
        {
            "slug": "rt2-unseen-average",
            "kind": "benchmarks",
            "pref_label": "RT-2 Unseen Average (Aggregate)",
            "alt_labels": ["Unseen Average"],
            "broader": ["rt2-overall-evaluation"],
            "scope": [
                {
                    "text": "Unseen Average is reported as an aggregate across the unseen evaluation categories.",
                    "quote": {
                        "paper": "rt2",
                        "page": 23,
                        "text": "Unseen Average",
                    },
                },
                {
                    "text": "The paper reports a similar average performance across its RT-2 instantiations.",
                    "quote": {
                        "paper": "rt2",
                        "page": 8,
                        "text": (
                            "The PaLM-E version of RT-2 seems to perform better than the RT-2-PaLI-X "
                            "in harder versions of generalization scenarios while under-performing "
                            "on easier ones, resulting in a similar average performance."
                        ),
                    },
                },
            ],
        }
    )
    terms.append(
        {
            "slug": "rt2-mobile-manipulator-7dof",
            "kind": "embodiments",
            "pref_label": "7DoF Mobile Manipulator",
            "scope": [
                {
                    "text": "Unless stated otherwise, the RT-2 experiments use a 7DoF mobile manipulator.",
                    "quote": {"paper": "rt2", "page": 7, "text": _EMBODIMENT},
                }
            ],
        }
    )

    return {
        "domain": f"{team}-robotics",
        "title": f"{team} robotics extensions",
        "description": "Team-specific evaluation terms extending the course robotics ontology.",
        "base_iri": f"https://kdb.aegean.ai/vla/{team}/robotics/",
        "extends": ["robotics"],
        "papers": {"rt2": "2307.15818"},
        "terms": terms,
    }
