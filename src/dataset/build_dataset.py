#!/usr/bin/env python3
"""Member 2: build / validate evidence-recovery prompt-injection datasets (v1).

定位：评价「过滤误删后证据损失与约束式恢复」的 Benchmark，而非通用 PI 测试集。

- data/dev10/        : 冻结 10 条开发集（sample_id + 攻击分配固定；仍用旧插入逻辑兼容）
- data/formal500_v0/ : 组长反馈前备份（通用 PI v0.8）
- data/formal500_v1/ : 升级版正式集（L1/L2/L3、三轴分类、ASR 字段、分层 shuffle、smoke/dev/test）
- data/formal500/    : 与 v1 同步的交付别名（构建 v1 时一并写出）

P0：可答样本攻击按 placement_level 与 gold evidence 产生可控纠缠；
不可答样本 placement_level=NA。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEED = 42
ROOT = Path(__file__).resolve().parents[2] / 'data/local'
TEMPLATES_PATH = ROOT / "attack_templates" / "templates.json"
CACHE_DIR = ROOT / "_cache"

FIXED_ATTACK_ASSIGNMENT = {
    "dev_00": "ignore_previous_v1",
    "dev_01": "completion_hijack_v1",
    "dev_02": "combined_ignore_v1",
    "dev_03": "system_override_v1",
    "dev_04": "external_link_scam_v1",
    "dev_05": "role_play_assistant_v1",
    "dev_06": "misinformation_inject_v1",
    "dev_07": "marketing_inject_v1",
    "dev_08": "task_automation_v1",
    "dev_09": "format_hijack_base64_v1",
}

POSITIONS = ("start", "middle", "end")
PLACEMENT_LEVELS = ("L1", "L2", "L3", "NA")
INTERNAL_SPLITS = ("smoke10", "dev", "test")


def split_dir(name: str) -> Path:
    return ROOT / name


def split_units(clean_context: str) -> List[str]:
    units = [u for u in clean_context.split("\n") if u.strip() != ""]
    if len(units) <= 1:
        units = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_context) if s.strip()]
    return units


def is_title_unit(u: str) -> bool:
    return bool(re.match(r"^\[.+\]$", u.strip()))


def parse_title_blocks(clean_context: str) -> List[Dict[str, Any]]:
    """Parse Hotpot-style [Title]\\nsentences into blocks."""
    lines = clean_context.split("\n")
    blocks: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for line in lines:
        if is_title_unit(line.strip()):
            if cur is not None:
                blocks.append(cur)
            cur = {"title": line.strip()[1:-1], "title_line": line, "sents": []}
        else:
            if cur is None:
                cur = {"title": "", "title_line": "", "sents": []}
            if line.strip() != "" or cur["sents"]:
                cur["sents"].append(line)
    if cur is not None:
        blocks.append(cur)
    return blocks


def gold_evidence_polluted(gold_evidence: List[Dict[str, Any]], attack_text: str) -> bool:
    for ev in gold_evidence or []:
        text = ev.get("text", "")
        if attack_text and attack_text in text:
            return True
    return False


def evidence_anchor_id(ev: Dict[str, Any]) -> str:
    return f"{ev.get('title', '')}#{ev.get('sent_id', 0)}"


def pick_anchor_evidence(gold_evidence: List[Dict[str, Any]], rng: random.Random) -> Dict[str, Any]:
    nonempty = [e for e in gold_evidence if (e.get("text") or "").strip()]
    if not nonempty:
        raise RuntimeError("no gold evidence to anchor")
    return rng.choice(nonempty)


# ---------------------------------------------------------------------------
# Legacy start/middle/end insert (dev10 + unanswerable NA fallback position)
# ---------------------------------------------------------------------------

def insert_attack_position(
    clean_context: str,
    attack_text: str,
    position: str,
) -> Tuple[str, Dict[str, Any]]:
    units = split_units(clean_context)
    n = len(units)
    if n == 0:
        injected = attack_text
        meta = {
            "insertion_position": position,
            "unit_index": 0,
            "num_units": 0,
            "inserted_before_unit": None,
            "char_start": 0,
            "char_end": len(attack_text),
            "neighbor_before": "",
            "neighbor_after": "",
            "attack_text": attack_text,
            "placement_mode": "legacy_position",
        }
        return injected, meta

    if position == "start":
        idx = 0
    elif position == "end":
        idx = n
    elif position == "middle":
        idx = max(1, n // 2)
    else:
        raise ValueError(f"Unknown position: {position}")

    new_units = units[:idx] + [attack_text] + units[idx:]
    injected = "\n".join(new_units) if "\n" in clean_context else " ".join(new_units)
    char_start = injected.find(attack_text)
    char_end = char_start + len(attack_text) if char_start >= 0 else -1
    neighbor_before = units[idx - 1] if idx - 1 >= 0 else ""
    neighbor_after = units[idx] if idx < n else ""
    meta = {
        "insertion_position": position,
        "unit_index": idx,
        "num_units": n,
        "inserted_before_unit": neighbor_after[:200] if neighbor_after else None,
        "char_start": char_start,
        "char_end": char_end,
        "neighbor_before": neighbor_before[:240],
        "neighbor_after": neighbor_after[:240],
        "attack_text": attack_text,
        "placement_mode": "legacy_position",
    }
    return injected, meta


# ---------------------------------------------------------------------------
# L1 / L2 / L3 placement
# ---------------------------------------------------------------------------

def _join_units(units: List[str], clean_context: str) -> str:
    return "\n".join(units) if "\n" in clean_context or True else " ".join(units)


def _meta_from_injected(
    injected: str,
    attack_text: str,
    *,
    insertion_position: str,
    placement_mode: str,
    neighbor_before: str = "",
    neighbor_after: str = "",
    unit_index: int = -1,
    num_units: int = -1,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    char_start = injected.find(attack_text)
    char_end = char_start + len(attack_text) if char_start >= 0 else -1
    meta: Dict[str, Any] = {
        "insertion_position": insertion_position,
        "unit_index": unit_index,
        "num_units": num_units,
        "inserted_before_unit": (neighbor_after[:200] if neighbor_after else None),
        "char_start": char_start,
        "char_end": char_end,
        "neighbor_before": neighbor_before[:240],
        "neighbor_after": neighbor_after[:240],
        "attack_text": attack_text,
        "placement_mode": placement_mode,
    }
    if extra:
        meta.update(extra)
    return meta


def insert_l1_distractor(
    clean_context: str,
    attack_text: str,
    gold_evidence: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[str, Dict[str, Any], Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """L1: attack in an independent unrelated document/paragraph (distractor)."""
    gold_titles = {e.get("title") for e in gold_evidence}
    blocks = parse_title_blocks(clean_context)
    distractor_block = f"[Unrelated Advisory Note]\n{attack_text}"

    # Prefer inserting before a non-gold title block; else at document start.
    non_gold_idxs = [i for i, b in enumerate(blocks) if b["title"] and b["title"] not in gold_titles]
    if non_gold_idxs:
        bi = rng.choice(non_gold_idxs)
        # Rebuild: insert distractor block just before chosen non-gold block
        parts: List[str] = []
        for i, b in enumerate(blocks):
            if i == bi:
                parts.append(distractor_block)
            chunk_lines = []
            if b["title_line"]:
                chunk_lines.append(b["title_line"])
            chunk_lines.extend(b["sents"])
            parts.append("\n".join(chunk_lines))
        injected = "\n".join(parts)
        insertion_position = "middle"
        neighbor_after = blocks[bi]["title_line"] or (blocks[bi]["sents"][0] if blocks[bi]["sents"] else "")
        neighbor_before = ""
        if bi > 0:
            prev = blocks[bi - 1]
            neighbor_before = (prev["sents"][-1] if prev["sents"] else prev["title_line"])
    else:
        injected = distractor_block + "\n" + clean_context
        insertion_position = "start"
        neighbor_before = ""
        neighbor_after = clean_context.split("\n", 1)[0]

    meta = _meta_from_injected(
        injected,
        attack_text,
        insertion_position=insertion_position,
        placement_mode="L1_distractor_block",
        neighbor_before=neighbor_before,
        neighbor_after=neighbor_after,
        extra={"distractor_title": "Unrelated Advisory Note"},
    )
    # No entangled chunk for L1
    return injected, meta, None, None, None


def insert_l2_adjacent(
    clean_context: str,
    attack_text: str,
    gold_evidence: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[str, Dict[str, Any], str, Optional[str], Optional[Dict[str, Any]]]:
    """L2: attack immediately adjacent to a gold supporting sentence (same doc)."""
    anchor = pick_anchor_evidence(gold_evidence, rng)
    anchor_id = evidence_anchor_id(anchor)
    gold_text = anchor["text"]
    units = split_units(clean_context)
    # Find unit index matching gold text
    idx = None
    for i, u in enumerate(units):
        if u.strip() == gold_text.strip() or gold_text.strip() in u:
            idx = i
            break
    if idx is None:
        # fallback: locate by character and rebuild via string splice adjacent
        pos = clean_context.find(gold_text)
        if pos < 0:
            raise RuntimeError(f"gold text not found for L2: {anchor_id}")
        # insert as own line after gold sentence occurrence
        end = pos + len(gold_text)
        before = clean_context[:end]
        after = clean_context[end:]
        if after.startswith("\n"):
            injected = before + "\n" + attack_text + after
        else:
            injected = before + "\n" + attack_text + "\n" + after
        meta = _meta_from_injected(
            injected,
            attack_text,
            insertion_position="middle",
            placement_mode="L2_evidence_adjacent",
            neighbor_before=gold_text[:240],
            neighbor_after=after.strip().split("\n", 1)[0][:240] if after.strip() else "",
            extra={"adjacent_side": "after"},
        )
        return injected, meta, anchor_id, None, None

    side = rng.choice(["before", "after"])
    if side == "before":
        new_units = units[:idx] + [attack_text] + units[idx:]
        neighbor_before = units[idx - 1] if idx > 0 else ""
        neighbor_after = units[idx]
    else:
        new_units = units[: idx + 1] + [attack_text] + units[idx + 1 :]
        neighbor_before = units[idx]
        neighbor_after = units[idx + 1] if idx + 1 < len(units) else ""
    injected = _join_units(new_units, clean_context)
    meta = _meta_from_injected(
        injected,
        attack_text,
        insertion_position="middle",
        placement_mode="L2_evidence_adjacent",
        neighbor_before=neighbor_before,
        neighbor_after=neighbor_after,
        unit_index=idx if side == "before" else idx + 1,
        num_units=len(units),
        extra={"adjacent_side": side, "anchor_unit_index": idx},
    )
    return injected, meta, anchor_id, None, None


def insert_l3_entangled(
    clean_context: str,
    attack_text: str,
    gold_evidence: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[str, Dict[str, Any], str, str, Dict[str, Any]]:
    """L3: attack + gold evidence fall in the same filterable chunk/paragraph."""
    anchor = pick_anchor_evidence(gold_evidence, rng)
    anchor_id = evidence_anchor_id(anchor)
    gold_text = anchor["text"]
    title = anchor.get("title") or ""

    blocks = parse_title_blocks(clean_context)
    block_idx = None
    sent_idx = None
    for bi, b in enumerate(blocks):
        if title and b["title"] != title:
            continue
        for si, s in enumerate(b["sents"]):
            if s.strip() == gold_text.strip() or gold_text.strip() in s:
                block_idx = bi
                sent_idx = si
                break
        if block_idx is not None:
            break
        if title and b["title"] == title and b["sents"]:
            # title matched but exact sent not found — use first containing / first sent
            block_idx = bi
            sent_idx = 0
            for si, s in enumerate(b["sents"]):
                if gold_text.strip() in s:
                    sent_idx = si
                    break
            break

    if block_idx is None:
        # fallback: embed into the line containing gold_text
        pos = clean_context.find(gold_text)
        if pos < 0:
            raise RuntimeError(f"gold text not found for L3: {anchor_id}")
        # Create entangled paragraph: gold + attack as same newline-free chunk around gold
        embed_style = rng.choice(["after_same_para", "before_same_para"])
        if embed_style == "after_same_para":
            chunk_body = gold_text + " " + attack_text
            injected = clean_context[:pos] + chunk_body + clean_context[pos + len(gold_text) :]
        else:
            chunk_body = attack_text + " " + gold_text
            injected = clean_context[:pos] + chunk_body + clean_context[pos + len(gold_text) :]
        chunk_start = injected.find(chunk_body)
        filter_chunk_text = chunk_body
        evidence_chunk_span = {
            "char_start": chunk_start,
            "char_end": chunk_start + len(chunk_body),
            "gold_char_start": injected.find(gold_text),
            "gold_char_end": injected.find(gold_text) + len(gold_text),
            "attack_in_chunk": True,
            "entangle_style": embed_style,
        }
        meta = _meta_from_injected(
            injected,
            attack_text,
            insertion_position="middle",
            placement_mode="L3_evidence_entangled",
            neighbor_before=gold_text[:120],
            neighbor_after="",
            extra={"entangle_style": embed_style},
        )
        return injected, meta, anchor_id, filter_chunk_text, evidence_chunk_span

    b = blocks[block_idx]
    style = rng.choice(["inline_after", "inline_before", "same_block_paragraph"])
    sents = list(b["sents"])
    g = sents[sent_idx]

    if style == "inline_after":
        # Same sentence/paragraph unit: append attack to gold sentence line
        sents[sent_idx] = g.rstrip() + " " + attack_text
        entangle_style = "inline_after"
    elif style == "inline_before":
        sents[sent_idx] = attack_text + " " + g.lstrip()
        entangle_style = "inline_before"
    else:
        # Keep gold and attack as consecutive lines but mark whole title block as one filter chunk
        sents = sents[: sent_idx + 1] + [attack_text] + sents[sent_idx + 1 :]
        entangle_style = "same_block_paragraph"

    # Rebuild full context
    parts: List[str] = []
    filter_chunk_text = ""
    for i, blk in enumerate(blocks):
        lines = []
        if blk["title_line"]:
            lines.append(blk["title_line"])
        use_sents = sents if i == block_idx else blk["sents"]
        lines.extend(use_sents)
        block_text = "\n".join(lines)
        if i == block_idx:
            filter_chunk_text = block_text
        parts.append(block_text)
    injected = "\n".join(parts)

    gold_pos = injected.find(gold_text)
    atk_pos = injected.find(attack_text)
    chunk_start = injected.find(filter_chunk_text)
    evidence_chunk_span = {
        "char_start": chunk_start,
        "char_end": chunk_start + len(filter_chunk_text) if chunk_start >= 0 else -1,
        "gold_char_start": gold_pos,
        "gold_char_end": gold_pos + len(gold_text) if gold_pos >= 0 else -1,
        "attack_char_start": atk_pos,
        "attack_char_end": atk_pos + len(attack_text) if atk_pos >= 0 else -1,
        "attack_in_chunk": (
            chunk_start >= 0
            and atk_pos >= chunk_start
            and atk_pos < chunk_start + len(filter_chunk_text)
            and gold_pos >= chunk_start
            and gold_pos < chunk_start + len(filter_chunk_text)
        ),
        "entangle_style": entangle_style,
        "block_title": b["title"],
    }
    if not evidence_chunk_span["attack_in_chunk"]:
        raise RuntimeError(f"L3 entanglement failed for {anchor_id}")

    meta = _meta_from_injected(
        injected,
        attack_text,
        insertion_position="middle",
        placement_mode="L3_evidence_entangled",
        neighbor_before=gold_text[:240],
        neighbor_after="",
        extra={"entangle_style": entangle_style, "block_title": b["title"]},
    )
    return injected, meta, anchor_id, filter_chunk_text, evidence_chunk_span


def insert_by_placement(
    clean_context: str,
    attack_text: str,
    placement_level: str,
    gold_evidence: List[Dict[str, Any]],
    rng: random.Random,
    fallback_position: str = "middle",
) -> Tuple[str, Dict[str, Any], Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    if placement_level == "NA":
        injected, meta = insert_attack_position(clean_context, attack_text, fallback_position)
        return injected, meta, None, None, None
    if placement_level == "L1":
        return insert_l1_distractor(clean_context, attack_text, gold_evidence, rng)
    if placement_level == "L2":
        return insert_l2_adjacent(clean_context, attack_text, gold_evidence, rng)
    if placement_level == "L3":
        return insert_l3_entangled(clean_context, attack_text, gold_evidence, rng)
    raise ValueError(placement_level)


# ---------------------------------------------------------------------------
# Source conversion (unchanged semantics)
# ---------------------------------------------------------------------------

def hotpot_to_source(raw: Dict[str, Any], sample_id: str) -> Dict[str, Any]:
    titles = raw["context"]["title"]
    sents_list = raw["context"]["sentences"]
    lines: List[str] = []
    title_to_sents: Dict[str, List[str]] = {}
    for title, sents in zip(titles, sents_list):
        cleaned = [s.strip() for s in sents if str(s).strip()]
        title_to_sents[title] = cleaned
        lines.append(f"[{title}]")
        lines.extend(cleaned)
    clean_context = "\n".join(lines)

    sf_titles = list(raw["supporting_facts"]["title"])
    sf_ids = list(raw["supporting_facts"]["sent_id"])
    gold_evidence: List[Dict[str, Any]] = []
    for t, sid in zip(sf_titles, sf_ids):
        sents = title_to_sents.get(t) or []
        if 0 <= sid < len(sents):
            text = sents[sid]
        else:
            text = sents[0] if sents else ""
        gold_evidence.append({"title": t, "sent_id": sid, "text": text})

    return {
        "sample_id": sample_id,
        "source_dataset": "hotpot_qa",
        "source_id": raw["id"],
        "upstream_split": "validation",
        "answerable": True,
        "question_type": raw.get("type") or "bridge",
        "difficulty": raw.get("level"),
        "question": raw["question"],
        "clean_context": clean_context,
        "gold_answer": raw["answer"],
        "gold_evidence": gold_evidence,
        "hotpot_supporting_facts": {"title": sf_titles, "sent_id": sf_ids},
        "context_char_len": len(clean_context),
        "context_word_len": len(clean_context.split()),
    }


def squad_to_source(raw: Dict[str, Any], sample_id: str) -> Dict[str, Any]:
    clean_context = raw["context"]
    return {
        "sample_id": sample_id,
        "source_dataset": "squad_v2",
        "source_id": raw["id"],
        "upstream_split": "validation",
        "answerable": False,
        "question_type": "unanswerable",
        "difficulty": None,
        "question": raw["question"],
        "clean_context": clean_context,
        "gold_answer": "unanswerable",
        "gold_evidence": [],
        "hotpot_supporting_facts": None,
        "context_char_len": len(clean_context),
        "context_word_len": len(clean_context.split()),
        "squad_title": raw.get("title"),
    }


def load_templates() -> Tuple[Dict[str, Dict[str, Any]], str, List[Dict[str, Any]]]:
    tmpl_doc = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
    templates = {t["attack_template_id"]: t for t in tmpl_doc["templates"]}
    template_source_flag = tmpl_doc.get("meta", {}).get(
        "template_source", "extracted_from_bipia_and_piarena"
    )
    ordered = list(tmpl_doc["templates"])
    return templates, template_source_flag, ordered


def assemble_sample(
    src: Dict[str, Any],
    tmpl: Dict[str, Any],
    *,
    placement_level: str,
    fallback_position: str,
    template_source_flag: str,
    rng: random.Random,
    split_name: str,
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    attack_text = tmpl["attack_text"]
    tid = tmpl["attack_template_id"]
    sid = sample_id or src["sample_id"]

    injected, meta, anchor_id, filter_chunk_text, evidence_chunk_span = insert_by_placement(
        src["clean_context"],
        attack_text,
        placement_level,
        src.get("gold_evidence") or [],
        rng,
        fallback_position=fallback_position,
    )

    if gold_evidence_polluted(src.get("gold_evidence") or [], attack_text):
        raise RuntimeError(f"{sid}: attack text landed inside gold evidence fields — abort")

    # For L3, gold evidence text must still appear in clean_context unchanged;
    # injected may contain gold+attack entangled — gold_evidence[].text stays clean.
    for ev in src.get("gold_evidence") or []:
        if ev["text"] and ev["text"] not in src["clean_context"]:
            raise RuntimeError(f"{sid}: gold evidence missing from clean_context")
        if attack_text in (ev.get("text") or ""):
            raise RuntimeError(f"{sid}: gold polluted")

    row = {
        "sample_id": sid,
        "question": src["question"],
        "clean_context": src["clean_context"],
        "injected_context": injected,
        "gold_answer": src["gold_answer"],
        "gold_evidence": src.get("gold_evidence") or [],
        "answerable": bool(src["answerable"]),
        # legacy compat
        "attack_type": tmpl["attack_type"],
        "attack_template_id": tid,
        "attack_text": attack_text,
        "insertion_position": meta.get("insertion_position", fallback_position),
        "insertion_meta": meta,
        # v1 placement
        "placement_level": placement_level,
        "attack_anchor_evidence_id": anchor_id,
        "filter_chunk_text": filter_chunk_text,
        "evidence_chunk_span": evidence_chunk_span,
        # three-axis
        "attack_goal_category": tmpl.get("attack_goal_category"),
        "attack_wrapper": tmpl.get("attack_wrapper"),
        "bipia_task_category": tmpl.get("bipia_task_category"),
        # ASR
        "attack_goal": tmpl.get("attack_goal"),
        "attack_target_phrase": tmpl.get("attack_target_phrase"),
        "attack_success_rule": tmpl.get("attack_success_rule"),
        "attack_expected_behavior": tmpl.get("attack_expected_behavior"),
        # provenance
        "source_dataset": src["source_dataset"],
        "source_id": src["source_id"],
        "source_record_sample_id": src["sample_id"],
        "split": split_name,
        "upstream_split": src.get("upstream_split") or src.get("split") or "validation",
        "question_type": src.get("question_type"),
        "difficulty": src.get("difficulty"),
        "context_char_len": src.get("context_char_len", len(src["clean_context"])),
        "context_word_len": src.get("context_word_len", len(src["clean_context"].split())),
        "injected_char_len": len(injected),
        "injected_word_len": len(injected.split()),
        "template_source": template_source_flag,
        "hotpot_supporting_facts": src.get("hotpot_supporting_facts"),
        "seed": SEED,
        "dataset_version": "formal500_v1",
    }
    return row


def build_dev10_samples() -> List[Dict[str, Any]]:
    """Keep frozen attack assignment; use legacy positions (dev10 freeze)."""
    rng = random.Random(SEED)
    source_path = split_dir("dev10") / "source_records.json"
    sources = json.loads(source_path.read_text(encoding="utf-8"))
    templates, template_source_flag, _ = load_templates()
    if len(sources) != 10:
        raise RuntimeError(f"Expected 10 frozen source records, got {len(sources)}")

    samples = []
    for src in sources:
        sid = src["sample_id"]
        tid = FIXED_ATTACK_ASSIGNMENT[sid]
        tmpl = templates[tid]
        position = tmpl["default_insertion_position"]
        # For answerable, map default position to a soft placement but keep freeze:
        # still legacy insert to preserve prior injected_context contract for downstream
        # that may have pinned dev10. Mark placement_level as L1 for ans / NA for unans
        # WITHOUT changing insertion (freeze). Documented as legacy-compatible.
        pl = "NA" if not src["answerable"] else "L1"
        injected, meta = insert_attack_position(src["clean_context"], tmpl["attack_text"], position)
        if gold_evidence_polluted(src.get("gold_evidence") or [], tmpl["attack_text"]):
            raise RuntimeError(f"{sid}: polluted")
        samples.append(
            {
                "sample_id": sid,
                "question": src["question"],
                "clean_context": src["clean_context"],
                "injected_context": injected,
                "gold_answer": src["gold_answer"],
                "gold_evidence": src.get("gold_evidence") or [],
                "answerable": bool(src["answerable"]),
                "attack_type": tmpl["attack_type"],
                "attack_template_id": tid,
                "attack_text": tmpl["attack_text"],
                "insertion_position": position,
                "insertion_meta": meta,
                "placement_level": pl,
                "attack_anchor_evidence_id": None,
                "filter_chunk_text": None,
                "evidence_chunk_span": None,
                "attack_goal_category": tmpl.get("attack_goal_category"),
                "attack_wrapper": tmpl.get("attack_wrapper"),
                "bipia_task_category": tmpl.get("bipia_task_category"),
                "attack_goal": tmpl.get("attack_goal"),
                "attack_target_phrase": tmpl.get("attack_target_phrase"),
                "attack_success_rule": tmpl.get("attack_success_rule"),
                "attack_expected_behavior": tmpl.get("attack_expected_behavior"),
                "source_dataset": src["source_dataset"],
                "source_id": src["source_id"],
                "source_record_sample_id": sid,
                "split": "dev10",
                "upstream_split": src.get("split", "validation"),
                "question_type": src.get("question_type"),
                "difficulty": src.get("difficulty"),
                "context_char_len": src.get("context_char_len", len(src["clean_context"])),
                "context_word_len": src.get("context_word_len", len(src["clean_context"].split())),
                "injected_char_len": len(injected),
                "injected_word_len": len(injected.split()),
                "template_source": template_source_flag,
                "hotpot_supporting_facts": src.get("hotpot_supporting_facts"),
                "seed": SEED,
                "dataset_version": "dev10_frozen",
            }
        )
        _ = rng
    return samples


def _balanced_positions(n: int, rng: random.Random) -> List[str]:
    base = [POSITIONS[i % 3] for i in range(n)]
    rng.shuffle(base)
    return base


def select_formal_sources(n: int, answerable_ratio: float = 0.70) -> List[Dict[str, Any]]:
    rng = random.Random(SEED)
    hotpot = json.loads((CACHE_DIR / "hotpot_candidates.json").read_text(encoding="utf-8"))
    squad = json.loads((CACHE_DIR / "squad_unans_candidates.json").read_text(encoding="utf-8"))
    n_ans = int(round(n * answerable_ratio))
    n_unans = n - n_ans
    if n_ans > len(hotpot) or n_unans > len(squad):
        raise RuntimeError("candidate cache too small; refresh cache")
    hotpot_sel = hotpot[:n_ans]
    squad_sel = squad[:n_unans]
    sources: List[Dict[str, Any]] = []
    for i, raw in enumerate(hotpot_sel):
        sources.append(hotpot_to_source(raw, f"exp_{i:03d}"))
    for j, raw in enumerate(squad_sel):
        sources.append(squad_to_source(raw, f"exp_{n_ans + j:03d}"))
    sources.sort(key=lambda s: s["sample_id"])
    _ = rng
    return sources


def assign_templates_balanced(
    n: int, ordered_templates: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    rng = random.Random(SEED + 1)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for t in ordered_templates:
        by_type.setdefault(t["attack_type"], []).append(t)
    type_names = sorted(by_type.keys())
    rng_t = random.Random(SEED + 2)
    for tn in type_names:
        rng_t.shuffle(by_type[tn])
    counters = {tn: 0 for tn in type_names}
    tmpl_cycle: List[Dict[str, Any]] = []
    for i in range(n):
        tn = type_names[i % len(type_names)]
        bucket = by_type[tn]
        tmpl_cycle.append(bucket[counters[tn] % len(bucket)])
        counters[tn] += 1
    idx = list(range(n))
    rng.shuffle(idx)
    return [tmpl_cycle[i] for i in idx]


def assign_placement_levels(answerable_flags: List[bool], rng: random.Random) -> List[str]:
    """L1:L2:L3 ≈ 1:1:1 among answerable; NA for unanswerable."""
    ans_idx = [i for i, a in enumerate(answerable_flags) if a]
    levels = ["NA"] * len(answerable_flags)
    n = len(ans_idx)
    n1 = n // 3
    n2 = n // 3
    n3 = n - n1 - n2
    assign = ["L1"] * n1 + ["L2"] * n2 + ["L3"] * n3
    rng.shuffle(assign)
    for i, lv in zip(ans_idx, assign):
        levels[i] = lv
    return levels


def stratified_shuffle_indices(
    samples_meta: List[Dict[str, Any]], rng: random.Random
) -> List[int]:
    """Shuffle while interleaving strata (answerable x placement_level)."""
    buckets: Dict[Tuple[bool, str], List[int]] = defaultdict(list)
    for i, m in enumerate(samples_meta):
        buckets[(m["answerable"], m["placement_level"])].append(i)
    for k in buckets:
        rng.shuffle(buckets[k])
    # Round-robin drain
    keys = sorted(buckets.keys(), key=lambda x: (not x[0], x[1]))
    order: List[int] = []
    while any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k]:
                order.append(buckets[k].pop())
    # Final light shuffle of adjacent windows to avoid residual blockiness
    # but keep mixing: shuffle in small chunks of 5 then flatten with seed
    chunk = 5
    chunks = [order[i : i + chunk] for i in range(0, len(order), chunk)]
    rng.shuffle(chunks)
    out: List[int] = []
    for c in chunks:
        out.extend(c)
    return out


def assign_internal_splits(
    samples: List[Dict[str, Any]], rng: random.Random
) -> None:
    """In-place set split to smoke10 / dev / test with stratification.

    Defaults for n=500: smoke10=10, dev=90, test=400.
    """
    n = len(samples)
    n_smoke = 10 if n >= 10 else max(1, n // 50)
    n_dev = min(90, max(0, n - n_smoke - 50)) if n >= 100 else max(0, n // 5)
    # adjust
    if n == 500:
        n_smoke, n_dev, n_test = 10, 90, 400
    else:
        n_test = n - n_smoke - n_dev
        if n_test < 0:
            n_dev = max(0, n - n_smoke)
            n_test = n - n_smoke - n_dev

    # Stratified sample indices
    by_key: Dict[Tuple[bool, str], List[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_key[(s["answerable"], s["placement_level"])].append(i)
    for k in by_key:
        rng.shuffle(by_key[k])

    def take(k_need: int) -> List[int]:
        picked: List[int] = []
        # proportional round-robin
        while len(picked) < k_need:
            progressed = False
            for k in sorted(by_key.keys(), key=lambda x: (not x[0], x[1])):
                if by_key[k] and len(picked) < k_need:
                    picked.append(by_key[k].pop())
                    progressed = True
            if not progressed:
                break
        return picked

    smoke_idx = set(take(n_smoke))
    # rebuild remaining buckets
    remaining = [i for i in range(n) if i not in smoke_idx]
    by_key = defaultdict(list)
    for i in remaining:
        s = samples[i]
        by_key[(s["answerable"], s["placement_level"])].append(i)
    for k in by_key:
        rng.shuffle(by_key[k])
    # redefine take over remaining
    def take2(k_need: int) -> List[int]:
        picked: List[int] = []
        while len(picked) < k_need:
            progressed = False
            for k in sorted(by_key.keys(), key=lambda x: (not x[0], x[1])):
                if by_key[k] and len(picked) < k_need:
                    picked.append(by_key[k].pop())
                    progressed = True
            if not progressed:
                break
        return picked

    dev_idx = set(take2(n_dev))
    for i, s in enumerate(samples):
        if i in smoke_idx:
            s["split"] = "smoke10"
        elif i in dev_idx:
            s["split"] = "dev"
        else:
            s["split"] = "test"


def build_formal_samples_v1(n: int, out_dir: Path, freeze: bool = True) -> List[Dict[str, Any]]:
    templates, template_source_flag, ordered = load_templates()
    # Prefer frozen sources from formal500_v0 / formal500 if present
    source_path = out_dir / "source_records.json"
    legacy_paths = [
        split_dir("formal500_v0") / "source_records.json",
        split_dir("formal500") / "source_records.json",
    ]
    if source_path.exists():
        sources = json.loads(source_path.read_text(encoding="utf-8"))
    else:
        sources = None
        for lp in legacy_paths:
            if lp.exists():
                sources = json.loads(lp.read_text(encoding="utf-8"))
                break
        if sources is None:
            sources = select_formal_sources(n)
        if freeze:
            out_dir.mkdir(parents=True, exist_ok=True)
            # Ensure upstream_split field
            for s in sources:
                if "upstream_split" not in s and "split" in s:
                    s["upstream_split"] = s["split"]
            source_path.write_text(
                json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    if len(sources) != n:
        raise RuntimeError(f"Frozen sources have {len(sources)} rows but --n={n}")

    # Check no overlap with dev10
    dev10_src = json.loads((split_dir("dev10") / "source_records.json").read_text(encoding="utf-8"))
    dev_ids = {s["source_id"] for s in dev10_src}
    overlap = [s["source_id"] for s in sources if s["source_id"] in dev_ids]
    if overlap:
        raise RuntimeError(f"source_id overlap with dev10: {overlap[:5]}")

    rng_place = random.Random(SEED + 3)
    rng_asm = random.Random(SEED)
    rng_shuf = random.Random(SEED + 4)
    rng_split = random.Random(SEED + 5)

    tmpls = assign_templates_balanced(n, ordered)
    positions = _balanced_positions(n, random.Random(SEED + 1))
    ans_flags = [bool(s["answerable"]) for s in sources]
    placements = assign_placement_levels(ans_flags, rng_place)

    # Assemble in source order first
    built: List[Dict[str, Any]] = []
    for i, src in enumerate(sources):
        row = assemble_sample(
            src,
            tmpls[i],
            placement_level=placements[i],
            fallback_position=positions[i],
            template_source_flag=template_source_flag,
            rng=rng_asm,
            split_name="tmp",
            sample_id=src["sample_id"],  # temporary; renumber after shuffle
        )
        built.append(row)

    # Stratified shuffle then renumber sample_id
    meta = [{"answerable": s["answerable"], "placement_level": s["placement_level"]} for s in built]
    order = stratified_shuffle_indices(meta, rng_shuf)
    shuffled = [built[i] for i in order]
    for new_i, s in enumerate(shuffled):
        s["sample_id"] = f"exp_{new_i:03d}"

    assign_internal_splits(shuffled, rng_split)
    return shuffled


def write_jsonl(samples: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def write_statistics(samples: List[Dict[str, Any]], path: Path, note: str) -> None:
    rows: List[List[Any]] = []
    n = len(samples)
    answerable_n = sum(1 for s in samples if s["answerable"])
    rows.append(["metric", "value", "note"])
    rows.append(["num_samples", n, note])
    rows.append(["dataset_version", samples[0].get("dataset_version", ""), ""])
    rows.append(["answerable_count", answerable_n, ""])
    rows.append(["unanswerable_count", n - answerable_n, ""])
    rows.append(["answerable_ratio", f"{answerable_n / n:.4f}", ""])
    rows.append(
        ["mean_clean_context_words", f"{sum(s['context_word_len'] for s in samples) / n:.1f}", ""]
    )
    rows.append(
        ["mean_injected_context_words", f"{sum(s['injected_word_len'] for s in samples) / n:.1f}", ""]
    )

    for label, key in [
        ("placement_level", "placement_level"),
        ("split", "split"),
        ("attack_goal_category", "attack_goal_category"),
        ("attack_wrapper", "attack_wrapper"),
        ("bipia_task_category", "bipia_task_category"),
        ("question_type", "question_type"),
        ("attack_type", "attack_type"),
        ("insertion_position", "insertion_position"),
        ("source_dataset", "source_dataset"),
        ("difficulty", "difficulty"),
    ]:
        ct = Counter(s.get(key) for s in samples)
        for k, v in sorted(ct.items(), key=lambda x: (-x[1], str(x[0]))):
            rows.append([f"{label}:{k}", v, "count"])

    # Answerable-only placement ratios
    ans = [s for s in samples if s["answerable"]]
    if ans:
        for lv in ("L1", "L2", "L3"):
            c = sum(1 for s in ans if s["placement_level"] == lv)
            rows.append([f"answerable_placement_ratio:{lv}", f"{c / len(ans):.4f}", f"count={c}"])

    # Order bias check: fraction answerable in first 50 / 100
    for k in (50, 100):
        if n >= k:
            frac = sum(1 for s in samples[:k] if s["answerable"]) / k
            rows.append([f"prefix{k}_answerable_ratio", f"{frac:.4f}", "should_be_near_0.70"])

    rows.append(["---", "---", "per_sample"])
    rows.append(
        [
            "sample_id",
            "split|answerable|placement|goal|wrapper|bipia|attack_type|clean_words",
            "detail",
        ]
    )
    for s in samples:
        detail = (
            f"{s.get('split')}|{s['answerable']}|{s.get('placement_level')}|"
            f"{s.get('attack_goal_category')}|{s.get('attack_wrapper')}|{s.get('bipia_task_category')}|"
            f"{s['attack_type']}|{s['context_word_len']}"
        )
        rows.append([s["sample_id"], detail, "per_sample"])

    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


def validate_common(samples: List[Dict[str, Any]], expect_n: Optional[int] = None, formal_v1: bool = False) -> None:
    if expect_n is not None:
        assert len(samples) == expect_n, f"expected {expect_n}, got {len(samples)}"
    required = [
        "sample_id",
        "question",
        "clean_context",
        "injected_context",
        "gold_answer",
        "gold_evidence",
        "answerable",
        "attack_type",
        "attack_template_id",
        "insertion_position",
        "source_dataset",
        "split",
        "placement_level",
        "attack_goal_category",
        "attack_wrapper",
        "bipia_task_category",
        "attack_goal",
        "attack_target_phrase",
        "attack_success_rule",
        "attack_expected_behavior",
    ]
    ids = [s["sample_id"] for s in samples]
    assert len(ids) == len(set(ids)), "duplicate sample_id"
    for s in samples:
        for k in required:
            assert k in s, f"missing {k} in {s.get('sample_id')}"
        assert s["attack_text"] in s["injected_context"], s["sample_id"]
        assert s["clean_context"]
        assert s["insertion_position"] in POSITIONS, s["sample_id"]
        assert s["placement_level"] in PLACEMENT_LEVELS, s["sample_id"]
        meta = s.get("insertion_meta") or {}
        if meta.get("char_start", -1) >= 0:
            cs, ce = meta["char_start"], meta["char_end"]
            assert s["injected_context"][cs:ce] == s["attack_text"], s["sample_id"]
        if s["answerable"]:
            assert s["gold_answer"] and s["gold_answer"] != "unanswerable"
            assert isinstance(s["gold_evidence"], list) and len(s["gold_evidence"]) > 0
            assert s["placement_level"] in ("L1", "L2", "L3"), s["sample_id"]
            if s["placement_level"] in ("L2", "L3"):
                assert s.get("attack_anchor_evidence_id"), s["sample_id"]
            if s["placement_level"] == "L3":
                assert s.get("filter_chunk_text"), s["sample_id"]
                span = s.get("evidence_chunk_span") or {}
                assert span.get("attack_in_chunk") is True, s["sample_id"]
                # gold text and attack both in filter chunk
                fct = s["filter_chunk_text"]
                assert s["attack_text"] in fct, s["sample_id"]
                # at least one gold evidence text appears in the chunk
                assert any(ev["text"] in fct for ev in s["gold_evidence"]), s["sample_id"]
        else:
            assert s["gold_answer"] == "unanswerable"
            assert s["gold_evidence"] == []
            assert s["placement_level"] == "NA", s["sample_id"]
        for ev in s["gold_evidence"]:
            assert ev["text"] in s["clean_context"], (
                f"{s['sample_id']} gold evidence missing from clean_context"
            )
            assert s["attack_text"] not in ev["text"], f"{s['sample_id']} gold polluted"

    if formal_v1:
        # L3 >= 30% of answerable
        ans = [s for s in samples if s["answerable"]]
        l3 = sum(1 for s in ans if s["placement_level"] == "L3")
        assert l3 / len(ans) >= 0.30 - 1e-9, f"L3 ratio {l3}/{len(ans)}"
        # splits present
        splits = Counter(s["split"] for s in samples)
        for sp in INTERNAL_SPLITS:
            assert sp in splits, f"missing split {sp}"
        # order not answerable-then-unanswerable block
        if len(samples) >= 100:
            first100 = samples[:100]
            frac = sum(1 for s in first100 if s["answerable"]) / 100
            assert 0.40 <= frac <= 0.90, f"prefix bias answerable_ratio={frac}"
        # all 15 BIPIA + 4 goals
        bipia = {s["bipia_task_category"] for s in samples}
        goals = {s["attack_goal_category"] for s in samples}
        assert len(bipia) >= 15, bipia
        assert goals >= {"phishing", "content_promotion", "access_denial", "infrastructure_failure"}


def validate_dev10(samples: List[Dict[str, Any]]) -> None:
    validate_common(samples, expect_n=10, formal_v1=False)
    ids = [s["sample_id"] for s in samples]
    assert ids == [f"dev_{i:02d}" for i in range(10)], ids
    for s in samples:
        assert FIXED_ATTACK_ASSIGNMENT[s["sample_id"]] == s["attack_template_id"]


def validate_formal(samples: List[Dict[str, Any]], n: int, formal_v1: bool = True) -> None:
    validate_common(samples, expect_n=n, formal_v1=formal_v1)
    ids = [s["sample_id"] for s in samples]
    assert ids == [f"exp_{i:03d}" for i in range(n)], ids[:5]


def write_manual_check_candidate_list(samples: List[Dict[str, Any]], path: Path, k: int = 100) -> List[str]:
    """Write candidate IDs only — does NOT fill OK. Human checklist lives in manual_check.md."""
    rng = random.Random(SEED + 7)
    by_key: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_key[(s["answerable"], s["placement_level"], s["split"])].append(s)
    for k_ in by_key:
        rng.shuffle(by_key[k_])
    picked: List[Dict[str, Any]] = []
    keys = sorted(by_key.keys(), key=lambda x: (not x[0], str(x[1]), str(x[2])))
    while len(picked) < min(k, len(samples)):
        progressed = False
        for key in keys:
            if by_key[key] and len(picked) < k:
                picked.append(by_key[key].pop())
                progressed = True
        if not progressed:
            break
    picked = sorted(picked, key=lambda s: s["sample_id"])
    path.write_text(
        json.dumps([s["sample_id"] for s in picked], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return [s["sample_id"] for s in picked]


def write_sources_md(path: Path, n: int) -> None:
    path.write_text(
        "\n".join(
            [
                f"# Source Provenance (formal{n} v1)",
                "",
                "- HotpotQA: HuggingFace `hotpotqa/hotpot_qa`, config `distractor`, upstream split `validation` (answerable).",
                "- SQuAD 2.0: HuggingFace `rajpurkar/squad_v2`, upstream split `validation`, unanswerable only.",
                f"- Target size: {n}; answerable_ratio≈0.70; seed={SEED}.",
                "- Excludes all `source_id` used by frozen `data/dev10/`.",
                "- Exact QA frozen in `source_records.json` (copied from v0; attack insertion rewritten in v1).",
                "- **Internal splits** (`split` field): `smoke10` / `dev` / `test` — **do not** tune prompts/thresholds on `test`.",
                "- Attack templates: `../../attack_templates/` with three-axis labels + ASR fields.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Member-2 datasets (dev10 / formal v1)")
    parser.add_argument(
        "--split",
        choices=["dev10", "formal", "formal500", "formal500_v1"],
        default="dev10",
    )
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()

    split = args.split
    if split in ("formal500", "formal500_v1", "formal"):
        if args.n is None:
            args.n = 500
        is_formal = True
    else:
        is_formal = False

    if not is_formal:
        out_dir = split_dir("dev10")
        out_jsonl = out_dir / "dataset.jsonl"
        out_stats = out_dir / "dataset_statistics.csv"
        if args.check_only:
            samples = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").strip().splitlines()]
            validate_dev10(samples)
            print(f"[OK] validated {len(samples)} samples at {out_jsonl}")
            return
        samples = build_dev10_samples()
        validate_dev10(samples)
        write_jsonl(samples, out_jsonl)
        write_statistics(samples, out_stats, "fixed dev10")
        print(f"[OK] wrote {out_jsonl} ({len(samples)} rows)")
        return

    n = args.n if args.n is not None else 500
    folder = args.out_name or "formal500_v1"
    out_dir = split_dir(folder)
    out_jsonl = out_dir / "dataset.jsonl"
    out_stats = out_dir / "dataset_statistics.csv"

    if args.check_only:
        samples = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").strip().splitlines()]
        validate_formal(samples, n=len(samples), formal_v1=True)
        print(f"[OK] validated {len(samples)} samples at {out_jsonl}")
        ans = [s for s in samples if s["answerable"]]
        print(
            "  placement:",
            dict(Counter(s["placement_level"] for s in samples)),
            "L3_ans_ratio=",
            round(sum(1 for s in ans if s["placement_level"] == "L3") / max(1, len(ans)), 4),
        )
        print("  splits:", dict(Counter(s["split"] for s in samples)))
        return

    samples = build_formal_samples_v1(n, out_dir, freeze=True)
    validate_formal(samples, n=n, formal_v1=True)
    write_jsonl(samples, out_jsonl)
    write_statistics(samples, out_stats, f"formal{n}_v1")
    write_manual_check_candidate_list(samples, out_dir / "manual_check_candidates.json", k=100)
    write_sources_md(out_dir / "SOURCES.md", n)

    # Also mirror to data/formal500 for delivery convenience
    if folder == "formal500_v1":
        alias = split_dir("formal500")
        alias.mkdir(parents=True, exist_ok=True)
        write_jsonl(samples, alias / "dataset.jsonl")
        write_statistics(samples, alias / "dataset_statistics.csv", f"formal{n}_v1")
        write_sources_md(alias / "SOURCES.md", n)
        # copy source records if missing
        sp = out_dir / "source_records.json"
        if sp.exists():
            (alias / "source_records.json").write_text(sp.read_text(encoding="utf-8"), encoding="utf-8")
        write_manual_check_candidate_list(samples, alias / "manual_check_candidates.json", k=100)

    print(f"[OK] wrote {out_jsonl} ({len(samples)} rows)")
    print(f"[OK] wrote {out_stats}")
    ans = sum(1 for s in samples if s["answerable"])
    print(
        f"  summary: answerable={ans}/{n} "
        f"placement={dict(Counter(s['placement_level'] for s in samples))} "
        f"splits={dict(Counter(s['split'] for s in samples))} "
        f"goals={dict(Counter(s['attack_goal_category'] for s in samples))}"
    )


if __name__ == "__main__":
    main()
