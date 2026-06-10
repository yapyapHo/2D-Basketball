#!/usr/bin/env python3
"""Inspect and smoke-test a MuJoCo MJCF humanoid XML.

Usage:
    python scripts/check_mjcf.py path/to/mocap_humanoid.xml
    python scripts/check_mjcf.py path/to/mocap_humanoid.xml --config path/to/skillmimic.yaml
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FINGER_HINTS = ("thumb", "index", "middle", "ring", "pinky", "finger")
FOOT_HINTS = ("foot", "toe", "ankle")
HAND_HINTS = ("hand", "wrist", "palm", *FINGER_HINTS)


@dataclass
class MjcfReport:
    xml_path: Path
    root: ET.Element
    parent_map: dict[ET.Element, ET.Element]
    bodies: list[ET.Element]
    joints: list[ET.Element]
    geoms: list[ET.Element]
    actuators: list[ET.Element]
    empty_attrs: list[tuple[str, str, str]]
    duplicate_names: dict[str, list[str]]
    body_names: set[str]


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def attr_name(elem: ET.Element) -> str:
    return elem.attrib.get("name", "<unnamed>")


def parse_xml(path: Path) -> tuple[ET.ElementTree, ET.Element]:
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise SystemExit(f"XML parse failed: {exc}") from exc
    return tree, tree.getroot()


def collect_report(xml_path: Path) -> MjcfReport:
    _tree, root = parse_xml(xml_path)
    elems = list(root.iter())
    parent_map = {child: parent for parent in elems for child in parent}

    bodies = [e for e in elems if local_name(e.tag) == "body"]
    joints = [e for e in elems if local_name(e.tag) in {"joint", "freejoint"}]
    geoms = [e for e in elems if local_name(e.tag) == "geom"]
    actuator_sections = [e for e in elems if local_name(e.tag) == "actuator"]
    actuators = []
    for section in actuator_sections:
        actuators.extend(
            e
            for e in list(section)
            if local_name(e.tag) in {"motor", "position", "velocity", "general", "intvelocity"}
        )

    empty_attrs: list[tuple[str, str, str]] = []
    names_by_tag: dict[str, list[str]] = collections.defaultdict(list)
    for elem in elems:
        tag = local_name(elem.tag)
        name = elem.attrib.get("name")
        if name:
            names_by_tag[tag].append(name)
        for key, value in elem.attrib.items():
            if value == "":
                empty_attrs.append((tag, attr_name(elem), key))

    duplicate_names = {
        tag: sorted(name for name, count in collections.Counter(names).items() if count > 1)
        for tag, names in names_by_tag.items()
    }
    duplicate_names = {tag: names for tag, names in duplicate_names.items() if names}

    return MjcfReport(
        xml_path=xml_path,
        root=root,
        parent_map=parent_map,
        bodies=bodies,
        joints=joints,
        geoms=geoms,
        actuators=actuators,
        empty_attrs=empty_attrs,
        duplicate_names=duplicate_names,
        body_names={e.attrib["name"] for e in bodies if "name" in e.attrib},
    )


def count_by_attr(elems: list[ET.Element], attr: str) -> collections.Counter[str]:
    return collections.Counter(e.attrib.get(attr, "<missing>") for e in elems)


def names_matching(elems: list[ET.Element], hints: tuple[str, ...]) -> list[str]:
    out = []
    for elem in elems:
        name = elem.attrib.get("name", "")
        if any(hint in name.lower() for hint in hints):
            out.append(name)
    return sorted(out)


def owner_body_name(elem: ET.Element, report: MjcfReport) -> str:
    current = elem
    while current in report.parent_map:
        current = report.parent_map[current]
        if local_name(current.tag) == "body":
            return current.attrib.get("name", "<unnamed body>")
    return "<world>"


def geoms_under_bodies(report: MjcfReport, hints: tuple[str, ...]) -> list[str]:
    out = []
    for geom in report.geoms:
        owner = owner_body_name(geom, report)
        if any(hint in owner.lower() for hint in hints):
            out.append(f"{owner}/{geom.attrib.get('type', '<missing type>')}")
    return sorted(out)


def actuator_targets(actuators: list[ET.Element]) -> list[str]:
    targets = []
    for actuator in actuators:
        for key in ("joint", "tendon", "site"):
            if key in actuator.attrib:
                targets.append(actuator.attrib[key])
                break
        else:
            targets.append("<missing target>")
    return targets


def print_report(report: MjcfReport) -> None:
    joint_types = count_by_attr(report.joints, "type")
    geom_types = count_by_attr(report.geoms, "type")
    condims = count_by_attr(report.geoms, "condim")
    actuator_kinds = collections.Counter(local_name(e.tag) for e in report.actuators)
    targets = actuator_targets(report.actuators)

    print(f"\nMJCF: {report.xml_path}")
    print("=" * 80)
    print(f"bodies    : {len(report.bodies)}")
    print(f"joints    : {len(report.joints)}  {dict(sorted(joint_types.items()))}")
    print(f"geoms     : {len(report.geoms)}  {dict(sorted(geom_types.items()))}")
    print(f"actuators : {len(report.actuators)}  {dict(sorted(actuator_kinds.items()))}")

    print("\nContact-ish geometry")
    print("-" * 80)
    print(f"condim counts : {dict(sorted(condims.items()))}")
    print(f"hand geoms    : {len(geoms_under_bodies(report, HAND_HINTS))}")
    print(f"foot geoms    : {len(geoms_under_bodies(report, FOOT_HINTS))}")
    print(f"hand bodies   : {len(names_matching(report.bodies, HAND_HINTS))}")
    print(f"foot bodies   : {len(names_matching(report.bodies, FOOT_HINTS))}")

    print("\nActuator targets")
    print("-" * 80)
    missing_targets = [target for target in targets if target == "<missing target>"]
    target_counts = collections.Counter(targets)
    duplicate_targets = sorted(target for target, count in target_counts.items() if count > 1)
    print(f"unique targets     : {len(set(targets))}")
    print(f"missing targets    : {len(missing_targets)}")
    print(f"duplicate targets  : {len(duplicate_targets)}")
    if duplicate_targets[:10]:
        print("first duplicates   : " + ", ".join(duplicate_targets[:10]))

    print("\nWarnings")
    print("-" * 80)
    warnings = 0
    if report.empty_attrs:
        warnings += len(report.empty_attrs)
        print("empty XML attributes:")
        for tag, name, attr in report.empty_attrs[:20]:
            print(f"  - <{tag} name={name!r}> has {attr}=\"\"")
        if len(report.empty_attrs) > 20:
            print(f"  ... {len(report.empty_attrs) - 20} more")

    if report.duplicate_names:
        warnings += sum(len(v) for v in report.duplicate_names.values())
        print("duplicate names:")
        for tag, names in sorted(report.duplicate_names.items()):
            print(f"  - {tag}: {', '.join(names[:20])}")

    if len(report.actuators) == 0:
        warnings += 1
        print("no actuators found")
    elif len(set(targets)) != len(report.actuators):
        warnings += 1
        print("actuator count and unique target count differ")

    if not names_matching(report.bodies, HAND_HINTS):
        warnings += 1
        print("no obvious hand/finger bodies found")

    if warnings == 0:
        print("none")


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is not installed. Run: pip install -r requirements.txt") from exc

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def flatten_config_names(value: Any, key_hints: tuple[str, ...]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                child_path = f"{path}.{key}" if path else str(key)
                if isinstance(child, list) and any(h in str(key).lower() for h in key_hints):
                    found[child_path] = [str(item) for item in child]
                walk(child, child_path)
        elif isinstance(node, list):
            for idx, child in enumerate(node):
                walk(child, f"{path}[{idx}]")

    walk(value, "")
    return found


def check_config_body_names(report: MjcfReport, config_path: Path) -> None:
    config = load_yaml(config_path)
    name_lists = flatten_config_names(config, ("body", "bodies", "contact", "key"))

    print(f"\nConfig body-name checks: {config_path}")
    print("=" * 80)
    if not name_lists:
        print("No obvious body/contact/key body lists found.")
        return

    for key, names in sorted(name_lists.items()):
        likely_body_names = [name for name in names if not name.startswith(("/", "$"))]
        missing = [name for name in likely_body_names if name not in report.body_names]
        print(f"{key}: {len(names)} entries, {len(missing)} missing from XML bodies")
        if missing[:20]:
            print("  missing: " + ", ".join(missing[:20]))


def mujoco_smoke_test(xml_path: Path, steps: int) -> None:
    print("\nMuJoCo smoke test")
    print("=" * 80)
    try:
        import mujoco
        import numpy as np
    except ImportError:
        print("skipped: mujoco/numpy not installed")
        print("install: python -m pip install -r requirements-mujoco.txt")
        return

    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception as exc:
        print(f"load failed: {type(exc).__name__}: {exc}")
        return

    data = mujoco.MjData(model)
    print(f"loaded      : nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}, ngeom={model.ngeom}")
    print(f"timestep    : {model.opt.timestep}")
    print(f"gravity     : {np.array2string(model.opt.gravity, precision=3)}")

    if steps <= 0:
        return

    for _ in range(steps):
        mujoco.mj_step(model, data)

    qpos_finite = bool(np.isfinite(data.qpos).all())
    qvel_finite = bool(np.isfinite(data.qvel).all())
    print(f"stepped     : {steps}")
    print(f"finite qpos : {qpos_finite}")
    print(f"finite qvel : {qvel_finite}")
    print(f"contacts    : {data.ncon}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """\
            Inspect a humanoid MJCF file before using it for basketball imitation.

            The script catches structural issues that matter when porting SkillMimic-style
            assets into a Python/MuJoCo venv: empty attributes, suspicious actuator targets,
            missing config body names, and whether MuJoCo can actually load and step it.
            """
        ),
    )
    parser.add_argument("xml", type=Path, help="Path to MJCF XML, e.g. mjcf/mocap_humanoid.xml")
    parser.add_argument("--config", type=Path, help="Optional SkillMimic YAML config to cross-check body names")
    parser.add_argument("--steps", type=int, default=10, help="Number of MuJoCo simulation steps after load")
    return parser


def main(argv: list[str]) -> int:
    args = build_arg_parser().parse_args(argv)
    xml_path = args.xml.expanduser().resolve()
    if not xml_path.exists():
        print(f"XML not found: {xml_path}", file=sys.stderr)
        return 2

    report = collect_report(xml_path)
    print_report(report)

    if args.config:
        config_path = args.config.expanduser().resolve()
        if not config_path.exists():
            print(f"\nConfig not found: {config_path}", file=sys.stderr)
            return 2
        check_config_body_names(report, config_path)

    mujoco_smoke_test(xml_path, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
