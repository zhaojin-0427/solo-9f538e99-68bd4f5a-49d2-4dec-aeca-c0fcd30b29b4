"""陶艺配温 Flask 应用：炉况设置、最优设温区间求解、取片清单与取出登记。"""
from __future__ import annotations

import json

from flask import (
    Flask, flash, redirect, render_template, request, url_for,
)

from . import db
from .kiln import (
    compute_basis, evaluate_groups, removal_plan, recheck_after_removal,
    run_groups_at, selection_status, solve, tile_feasible_range,
)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "kiln-demo-secret"
    db.init_db()

    # ---------- 小工具 ----------
    def load_ctx():
        conn = db.get_conn()
        tiles = db.load_tiles(conn)
        offsets = json.loads(db.get_setting(conn, "layer_offsets", "{}"))
        bounds = (
            int(db.get_setting(conn, "temp_low", "0")),
            int(db.get_setting(conn, "temp_high", "0")),
        )
        must_keep = json.loads(db.get_setting(conn, "must_keep", "[]"))
        raw_sel = db.get_setting(conn, "selected_temp", "")
        selected_temp = int(raw_sel) if raw_sel else None
        stored_basis = db.get_setting(conn, "selected_basis", "") or None
        return conn, tiles, offsets, bounds, must_keep, selected_temp, stored_basis

    def current_status(tiles, offsets, bounds, must_keep,
                       selected_temp, stored_basis):
        """区间/组状态始终按同一份炉况与取出记录（同一请求快照）计算。"""
        basis = compute_basis(tiles, offsets, bounds, must_keep)
        status = selection_status(
            tiles, offsets, bounds, must_keep,
            selected_temp, stored_basis, basis,
        )
        return basis, status

    def parse_offsets(form, layers):
        offsets, errors = {}, []
        for layer in layers:
            raw = form.get(f"offset_{layer}", "").strip()
            if raw == "":
                errors.append(f"缺少【{layer}】的实测温差")
                continue
            try:
                offsets[layer] = int(raw)
            except ValueError:
                errors.append(f"【{layer}】温差必须是整数摄氏度")
        return offsets, errors

    # ---------- 首页：总览 ----------
    @app.route("/")
    def index():
        conn, tiles, offsets, bounds, must_keep, selected_temp, stored_basis = load_ctx()
        info = evaluate_groups(tiles, offsets)
        missing_offsets = sorted({t.layer for t in tiles if t.layer not in offsets})
        logs = db.removal_log(conn)
        _, status = current_status(
            tiles, offsets, bounds, must_keep, selected_temp, stored_basis
        )
        return render_template(
            "index.html",
            info=info, offsets=offsets, bounds=bounds, must_keep=must_keep,
            selected_temp=selected_temp, missing_offsets=missing_offsets,
            logs=logs, tile_count=len(tiles), status=status,
        )

    # ---------- 炉况设置 ----------
    @app.route("/settings", methods=["GET", "POST"])
    def settings_page():
        conn = db.get_conn()
        if request.method == "POST":
            errors = []
            try:
                low = int(request.form.get("temp_low", ""))
                high = int(request.form.get("temp_high", ""))
            except ValueError:
                low = high = None
                errors.append("设温上下限必须是整数摄氏度")
            if low is not None and low > high:
                errors.append("设温下限不能大于上限")

            layers = sorted({t.layer for t in db.load_tiles(conn)})
            offsets, off_errors = parse_offsets(request.form, layers)
            errors.extend(off_errors)

            group_names = sorted({t.group_name for t in db.load_tiles(conn)})
            picked = request.form.getlist("must_keep")
            unknown = [g for g in picked if g not in group_names]
            if unknown:
                errors.append("未知的必留组：" + "、".join(unknown))

            if errors:
                for e in errors:
                    flash(e, "error")
            else:
                db.set_setting(conn, "temp_low", str(low))
                db.set_setting(conn, "temp_high", str(high))
                db.set_setting(conn, "layer_offsets", json.dumps(offsets, ensure_ascii=False))
                db.set_setting(conn, "must_keep", json.dumps(picked, ensure_ascii=False))
                conn.commit()
                flash("炉况设置已保存", "ok")
                return redirect(url_for("settings_page"))

        tiles = db.load_tiles(conn)
        offsets = json.loads(db.get_setting(conn, "layer_offsets", "{}"))
        bounds = (
            db.get_setting(conn, "temp_low", ""),
            db.get_setting(conn, "temp_high", ""),
        )
        must_keep = json.loads(db.get_setting(conn, "must_keep", "[]"))
        layers = sorted({t.layer for t in tiles})
        group_names = sorted({t.group_name for t in tiles})
        return render_template(
            "settings.html", layers=layers, group_names=group_names,
            offsets=offsets, bounds=bounds, must_keep=must_keep,
        )

    # ---------- 求最优设温区间 ----------
    @app.route("/plan")
    def plan_page():
        conn, tiles, offsets, bounds, must_keep, selected_temp, stored_basis = load_ctx()
        missing = sorted({t.layer for t in tiles if t.layer not in offsets})
        result = None
        if missing:
            flash("以下层缺少实测温差，无法求解：" + "、".join(missing), "error")
        else:
            result = solve(tiles, offsets, bounds, must_keep)
        info = evaluate_groups(tiles, offsets)
        _, status = current_status(
            tiles, offsets, bounds, must_keep, selected_temp, stored_basis
        )
        return render_template(
            "plan.html", result=result, info=info, must_keep=must_keep,
            bounds=bounds, offsets=offsets, selected_temp=selected_temp,
            status=status,
        )

    # ---------- 选温 ----------
    @app.post("/plan/select")
    def select_temp():
        conn, tiles, offsets, bounds, must_keep, _, _ = load_ctx()
        missing = sorted({t.layer for t in tiles if t.layer not in offsets})
        if missing:
            flash("以下层缺少实测温差，无法选温，请先在炉况设置补全："
                  + "、".join(missing), "error")
            return redirect(url_for("plan_page"))
        try:
            temp = int(request.form.get("temp", ""))
        except ValueError:
            flash("设温必须是整数摄氏度", "error")
            return redirect(url_for("plan_page"))
        if not (bounds[0] <= temp <= bounds[1]):
            flash(f"设温 {temp}℃ 超出本炉上下限 {bounds[0]}~{bounds[1]}℃", "error")
            return redirect(url_for("plan_page"))
        keep, _ = run_groups_at(tiles, offsets, temp)
        if not set(must_keep).issubset(keep):
            flash(f"设温 {temp}℃ 无法保住全部必留组，请在可行区间内选温", "error")
            return redirect(url_for("plan_page"))
        # 选温以入账时的炉况、试片和取出记录为准，存下依据指纹
        basis = compute_basis(tiles, offsets, bounds, must_keep)
        db.set_setting(conn, "selected_temp", str(temp))
        db.set_setting(conn, "selected_basis", basis)
        conn.commit()
        flash(f"已按当前炉况选温 {temp}℃，可查看取片清单", "ok")
        return redirect(url_for("removals_page"))

    # ---------- 取片清单 + 取出登记 ----------
    @app.route("/removals", methods=["GET"])
    def removals_page():
        conn, tiles, offsets, bounds, must_keep, selected_temp, stored_basis = load_ctx()
        # 区间与组状态按同一份炉况和取出记录计算
        basis, status = current_status(
            tiles, offsets, bounds, must_keep, selected_temp, stored_basis
        )
        warnings = recheck_after_removal(tiles, offsets)
        plan = None
        fallback = None
        if selected_temp is not None and status["status"] in ("valid", "stale"):
            # 选温仍成立：按当前依据生成常规取片清单
            plan = removal_plan(tiles, offsets, selected_temp)
        elif selected_temp is not None:
            # 选温失效：撤下常规清单，但实际取出仍可照实登记。
            # 缺片组尚在窑内的试片置顶并默认勾选，其余在窑试片也列出。
            cascade = {w["group"]: w for w in warnings}
            fallback = sorted(
                (t for t in tiles if not t.removed),
                key=lambda t: (t.group_name not in cascade, t.layer,
                               t.group_name, t.code),
            )
        return render_template(
            "removals.html", plan=plan, bounds=bounds, offsets=offsets,
            selected_temp=selected_temp, warnings=warnings, status=status,
            fallback=fallback,
        )

    @app.post("/removals/register")
    def register():
        conn = db.get_conn()
        ids = request.form.getlist("tile_ids")
        if not ids:
            flash("未勾选任何试片", "error")
            return redirect(url_for("removals_page"))
        count = 0
        for raw in ids:
            try:
                tile_id = int(raw)
            except ValueError:
                continue
            if db.register_removal(conn, tile_id, note=request.form.get("note", "")):
                count += 1
        conn.commit()
        # 登记后立即按同一份炉况与取出记录重新核对；选温失效/无解期间登记同样保留
        tiles = db.load_tiles(conn)
        warnings = recheck_after_removal(
            tiles, json.loads(db.get_setting(conn, "layer_offsets", "{}"))
        )
        if warnings:
            groups = "、".join(w["group"] for w in warnings)
            flash(
                f"本次新登记取出 {count} 片（已登记过的试片自动跳过）。"
                f"重新核对发现缺片组（{groups}）仍有试片在窑，"
                "按规则这些试片也须取出，请在下方清单继续登记。",
                "warn",
            )
        else:
            flash(f"本次新登记取出 {count} 片，重新核对通过：窑内不存在缺片组", "ok")
        return redirect(url_for("removals_page"))

    # ---------- 取出记录 ----------
    @app.route("/records")
    def records_page():
        conn = db.get_conn()
        logs = db.removal_log(conn)
        return render_template("records.html", logs=logs)

    # ---------- 试片管理 ----------
    @app.route("/tiles", methods=["GET", "POST"])
    def tiles_page():
        conn = db.get_conn()
        if request.method == "POST":
            action = request.form.get("action", "")
            if action == "add":
                try:
                    low = int(request.form["low"])
                    high = int(request.form["high"])
                except (KeyError, ValueError):
                    flash("温区上下限必须是整数", "error")
                    return redirect(url_for("tiles_page"))
                if low > high:
                    flash("温区下限不能大于上限", "error")
                    return redirect(url_for("tiles_page"))
                try:
                    conn.execute(
                        "INSERT INTO tiles(code, group_name, glaze, low, high, layer, note)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (
                            request.form["code"].strip(),
                            request.form["group_name"].strip(),
                            request.form["glaze"].strip(),
                            low, high,
                            request.form["layer"].strip(),
                            request.form.get("note", "").strip() or None,
                        ),
                    )
                    conn.commit()
                    flash("试片已添加", "ok")
                except Exception as exc:  # sqlite3.IntegrityError 等
                    flash(f"添加失败：{exc}", "error")
            elif action == "reset":
                db.reset_db()
                flash("已恢复演示数据并清空全部取出记录", "warn")
            return redirect(url_for("tiles_page"))

        tiles = db.load_tiles(conn)
        offsets = json.loads(db.get_setting(conn, "layer_offsets", "{}"))
        rows = []
        for t in tiles:
            r = tile_feasible_range(t, offsets)
            rows.append((t, r))
        return render_template("tiles.html", rows=rows, offsets=offsets)

    return app
