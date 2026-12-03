"""配温核心算法（纯函数，不依赖 Flask / 数据库，便于单元测试）。

领域约定：
- 温度一律为整数摄氏度，温区 [low, high] 含端点。
- 设温 T 为老师在仪表盘上设定的炉温；某层的实际温度 = T + 该层实测温差。
- 试片的可接受温区是针对其所在层“实际温度”的要求。
- 全组齐全 = 同组所有试片均在窑内（没有任何一片已登记取出）。
- 组可留窑 = 全组齐全 且 组内每片在 T 下都能达标（实际温度落入各自温区）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    id: int
    code: str
    group_name: str
    glaze: str
    low: int          # 可接受实际温度下限（含）
    high: int         # 可接受实际温度上限（含）
    layer: str        # 所在层
    removed: bool     # 是否已实际取出
    removed_at: str | None
    note: str | None


def tile_feasible_range(tile: Tile, offsets: dict[str, int]) -> tuple[int, int] | None:
    """单片对“设温 T”的可行整数区间。

    实际温度 = T + 层温差 d，要求 low <= T + d <= high
    => low - d <= T <= high - d。
    试片所在层缺少温差数据时返回 None（无法判定）。
    """
    if tile.layer not in offsets:
        return None
    d = offsets[tile.layer]
    return tile.low - d, tile.high - d


def intersect_ranges(ranges: list[tuple[int, int]]) -> tuple[int, int] | None:
    """多个含端点整数区间的交集；空列表或无交集返回 None。"""
    if not ranges:
        return None
    lo = max(r[0] for r in ranges)
    hi = min(r[1] for r in ranges)
    return (lo, hi) if lo <= hi else None


def group_feasible_range(tiles: list[Tile], offsets: dict[str, int]) -> tuple[int, int] | None:
    """一组试片全部达标所需的设温区间。

    组为空、某片缺少层温差、或区间无交集时返回 None。
    """
    if not tiles:
        return None
    ranges = []
    for t in tiles:
        r = tile_feasible_range(t, offsets)
        if r is None:
            return None
        ranges.append(r)
    return intersect_ranges(ranges)


def is_group_complete(tiles: list[Tile]) -> bool:
    """全组齐全：组非空且没有任何一片已取出。"""
    return bool(tiles) and all(not t.removed for t in tiles)


def evaluate_groups(
    tiles: list[Tile], offsets: dict[str, int]
) -> dict[str, dict]:
    """按组汇总，给出每组的齐全度与可行设温区间。"""
    groups: dict[str, list[Tile]] = {}
    for t in tiles:
        groups.setdefault(t.group_name, []).append(t)

    result: dict[str, dict] = {}
    for name, members in sorted(groups.items()):
        complete = is_group_complete(members)
        feasible = group_feasible_range(members, offsets)
        result[name] = {
            "name": name,
            "tiles": sorted(members, key=lambda x: x.code),
            "total": len(members),
            "inside": sum(1 for t in members if not t.removed),
            "complete": complete,
            "feasible": feasible,
        }
    return result


def run_groups_at(
    tiles: list[Tile], offsets: dict[str, int], temp: int
) -> tuple[set[str], set[str]]:
    """在设温 temp 下返回 (可留窑组集合, 需取片组集合)。

    不完整组（已有取出记录）天然不能留；完整组再看每片是否达标。
    """
    keep: set[str] = set()
    drop: set[str] = set()
    for name, info in evaluate_groups(tiles, offsets).items():
        if info["complete"] and info["feasible"] is not None:
            lo, hi = info["feasible"]
            if lo <= temp <= hi:
                keep.add(name)
                continue
        drop.add(name)
    return keep, drop


def solve(
    tiles: list[Tile],
    offsets: dict[str, int],
    bounds: tuple[int, int],
    must_keep: list[str],
) -> dict:
    """求“保住全部必留组且留组数最多”的所有设温区间。

    返回结构：
    {
      "feasible": bool,                 # 必留组是否存在共同可行温度
      "must_keep_range": (lo, hi)|None, # 必留组交集区间
      "max_kept": int,                  # 最优方案留组数（无解时为 0）
      "intervals": [(lo, hi, kept_count, kept_groups), ...],
      "reason": str | None,             # 无解原因
    }
    """
    bound_lo, bound_hi = bounds
    info = evaluate_groups(tiles, offsets)
    group_names = set(info)

    missing = [g for g in must_keep if g not in group_names]
    must_incomplete = [
        g for g in must_keep if g in group_names and not info[g]["complete"]
    ]
    must_norange = [
        g for g in must_keep
        if g in group_names and info[g]["complete"] and info[g]["feasible"] is None
    ]
    if missing or must_incomplete or must_norange:
        reasons = []
        if missing:
            reasons.append("必留组不存在：" + "、".join(missing))
        if must_incomplete:
            reasons.append("必留组已不齐全（有试片取出记录）：" + "、".join(must_incomplete))
        if must_norange:
            reasons.append("必留组缺少层温差数据或温区无交集：" + "、".join(must_norange))
        return {
            "feasible": False,
            "must_keep_range": None,
            "max_kept": 0,
            "intervals": [],
            "reason": "；".join(reasons),
        }

    must_ranges = [info[g]["feasible"] for g in must_keep]
    if must_ranges:
        common = intersect_ranges(must_ranges)
        if common is None:
            return {
                "feasible": False,
                "must_keep_range": None,
                "max_kept": 0,
                "intervals": [],
                "reason": "各必留组的可行温区没有交集，无法同时保住",
            }
        common = (max(common[0], bound_lo), min(common[1], bound_hi))
        if common[0] > common[1]:
            return {
                "feasible": False,
                "must_keep_range": common,
                "max_kept": 0,
                "intervals": [],
                "reason": "必留组共同温区超出本炉设温上下限",
            }
    else:
        # 无必留组时，整个设温上下限都是候选范围
        common = (bound_lo, bound_hi)

    # 枚举设温上下限内的每个整数温度（温度为整数摄氏度，范围通常很小）
    best: list[tuple[int, set[str]]] = []
    max_kept = 0
    for temp in range(bound_lo, bound_hi + 1):
        keep, _ = run_groups_at(tiles, offsets, temp)
        if not set(must_keep).issubset(keep):
            continue
        if len(keep) > max_kept:
            max_kept = len(keep)
            best = [(temp, keep)]
        elif len(keep) == max_kept:
            best.append((temp, keep))

    # 把相邻温度（且留组集合相同）合并成含端点区间
    intervals: list[list] = []
    for temp, keep in best:
        if intervals and temp == intervals[-1][1] + 1 and keep == intervals[-1][3]:
            intervals[-1][1] = temp
        else:
            intervals.append([temp, temp, len(keep), set(keep)])

    return {
        "feasible": True,
        "must_keep_range": common,
        "max_kept": max_kept,
        "intervals": [
            (lo, hi, count, sorted(groups)) for lo, hi, count, groups in intervals
        ],
        "reason": None,
    }


def removal_plan(
    tiles: list[Tile], offsets: dict[str, int], temp: int
) -> dict:
    """选定设温后生成取片清单，并按规则核对。

    返回每个在窑试片的留/取判定、按层与组的清单，以及缺片组联动提示。
    """
    keep_groups, drop_groups = run_groups_at(tiles, offsets, temp)
    rows = []
    for t in sorted(tiles, key=lambda x: (x.layer, x.group_name, x.code)):
        if t.removed:
            action = "已取出"
        elif t.group_name in keep_groups:
            action = "留窑"
        else:
            action = "取出"
        r = tile_feasible_range(t, offsets)
        actual = temp + offsets[t.layer] if t.layer in offsets else None
        ok = (r is not None and r[0] <= temp <= r[1])
        rows.append({
            "tile": t,
            "actual_temp": actual,
            "in_range": ok,
            "action": action,
        })
    to_remove = [row for row in rows if row["action"] == "取出"]
    # 缺片组：已不齐全（缺片）但仍有试片在窑内 —— 这些在窑片也必须取出
    cascade_groups = sorted({
        t.group_name for t in tiles
        if not t.removed
        and any(u.removed for u in tiles if u.group_name == t.group_name)
    })
    return {
        "temp": temp,
        "keep_groups": sorted(keep_groups),
        "drop_groups": sorted(drop_groups),
        "rows": rows,
        "to_remove": to_remove,
        "cascade_groups": cascade_groups,
    }


def recheck_after_removal(tiles: list[Tile], offsets: dict[str, int]) -> list[dict]:
    """登记实际取出后重新核对：列出仍有在窑片的缺片组及其在窑试片。"""
    info = evaluate_groups(tiles, offsets)
    warnings = []
    for name, data in info.items():
        if not data["complete"] and data["inside"] > 0:
            warnings.append({
                "group": name,
                "inside": [t for t in data["tiles"] if not t.removed],
                "removed_count": data["total"] - data["inside"],
            })
    return warnings


def compute_basis(
    tiles: list[Tile],
    offsets: dict[str, int],
    bounds: tuple[int, int],
    must_keep: list[str],
) -> str:
    """计算当前炉况、试片与取出记录的依据指纹。

    选温时把当时的依据指纹一并存下；之后任一依据变化（设温上下限、
    各层温差、必留组、试片增删/温区/层、取出登记）都会使指纹改变，
    据此判断旧选温/旧清单是否已“过期”。
    """
    payload = {
        "bounds": list(bounds),
        "offsets": dict(sorted(offsets.items())),
        "must_keep": list(must_keep),
        "tiles": sorted(
            (
                t.id, t.code, t.group_name, t.low, t.high, t.layer,
                bool(t.removed),
            )
            for t in tiles
        ),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def selection_status(
    tiles: list[Tile],
    offsets: dict[str, int],
    bounds: tuple[int, int],
    must_keep: list[str],
    selected_temp: int | None,
    stored_basis: str | None,
    current_basis: str,
) -> dict:
    """按当前炉况、试片和取出记录核对已选设温是否仍然成立。

    保留原选温的充要条件（全部满足）：
      1. 选温仍在当前设温上下限内；
      2. 所有在窑试片所在层的温差齐全；
      3. 必留组当前仍可同时保住（齐全、有可行区间、温区有交集、
         不超出上下限），且该选温能保住全部必留组。
    否则返回失效原因，调用方据此撤下常规取片清单。

    status 取值：
      - "none"      尚未选温
      - "invalid"   选温已失效（含必留组无解），reason 给出原因
      - "stale"     选温仍成立，但依据已变化，区间/清单结果仅作过期参考
      - "valid"     选温与依据均有效
    """
    if selected_temp is None:
        return {"status": "none", "reason": None}

    reasons: list[str] = []
    bound_lo, bound_hi = bounds
    if not (bound_lo <= selected_temp <= bound_hi):
        reasons.append(
            f"原选温 {selected_temp}℃ 已不在当前设温上下限"
            f"{bound_lo}~{bound_hi}℃ 内"
        )

    missing = sorted({t.layer for t in tiles if t.layer not in offsets})
    if missing:
        reasons.append("以下层缺少实测温差，无法核对实际温度：" + "、".join(missing))

    # 必留组当前是否仍可同时保住（复用同一套炉况与取出记录求解）
    solved = solve(tiles, offsets, bounds, must_keep)
    if not solved["feasible"]:
        reasons.append("必留组已无法同时保住：" + (solved["reason"] or "条件已变化"))
    elif not reasons:
        keep, _ = run_groups_at(tiles, offsets, selected_temp)
        if not set(must_keep).issubset(keep):
            reasons.append(
                f"设温 {selected_temp}℃ 下已无法保住全部必留组"
                "（组齐全度或达标情况已变化）"
            )

    if reasons:
        return {"status": "invalid", "reason": "；".join(reasons)}
    if not stored_basis:
        # 旧版本遗留的选温没有依据指纹：条件仍成立，但只能作过期参考
        return {
            "status": "stale",
            "reason": "该选温缺少入账依据指纹（旧版本数据），以下结果按当前依据"
                      "重新计算，旧结果仅作过期参考",
        }
    if stored_basis != current_basis:
        return {
            "status": "stale",
            "reason": "炉况、试片或取出记录在选温后发生过变化，以下结果按当前依据"
                      "重新计算，旧结果仅作过期参考",
        }
    return {"status": "valid", "reason": None}
