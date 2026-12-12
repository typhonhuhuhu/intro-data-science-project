from itertools import chain

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, ticker
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely as shp

from .analysis import GRID_MIN, STATE_MIN, write_csv

INK = "#203048"
MUTED = "#4a596c"
LAND = "#f0f2f5"
EMPTY = "#e1e6eb"
LOW = "#c2cbd3"
EDGE = "#a4b1bd"
CONTIGUOUS = (-2_580_000, 2_290_000, 80_000, 3_370_000)
BLUE = LinearSegmentedColormap.from_list("project_blue", ["#e8f3ff", "#8cbce9", "#2b6cb0", "#193b68"])
ORANGE = LinearSegmentedColormap.from_list("project_orange", ["#fff1d9", "#fac37f", "#dd6b20", "#8a2e19"])
TEAL = LinearSegmentedColormap.from_list("project_teal", ["#e3f4ef", "#8bcbbb", "#2f855a", "#155340"])


def configure():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC"):
        if name in installed:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    else:
        raise RuntimeError("请安装 Microsoft YaHei、Noto Sans CJK SC 或黑体以生成中文图表")
    plt.rcParams.update({
        "font.size": 12, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "svg.fonttype": "path", "figure.facecolor": "white",
        "hatch.color": MUTED, "hatch.linewidth": .65,
    })


def patches(shape):
    if shape.geom_type != "Polygon":
        return list(chain.from_iterable(patches(part) for part in getattr(shape, "geoms", ())))
    polygon = shp.orient_polygons(shape, exterior_cw=False)
    sub = []
    for ring in [polygon.exterior, *polygon.interiors]:
        vertices = np.asarray(ring.coords)
        sub.append(Path(vertices, closed=True))
    return [PathPatch(Path.make_compound_path(*sub))]


def main_axis(ax, bounds=CONTIGUOUS):
    ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect="equal")
    ax.set_axis_off()


def base(ax, shapes, fill=LAND, edge="white", width=.45):
    for part in shapes.values():
        ax.add_collection(PatchCollection(patches(part), facecolor=fill, edgecolor=edge, linewidth=width, zorder=1))


def outlines(ax, shapes, width=.35):
    for part in shapes.values():
        ax.add_collection(PatchCollection(patches(part), facecolor="none", edgecolor=EDGE, linewidth=width, zorder=4))


def top_text(fig, title, subtitle):
    fig.text(.07, .939, title, fontsize=24, weight="bold", va="center")
    fig.text(.071, .881, subtitle, fontsize=11.5, color=MUTED, va="center")


def finish(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=240, facecolor="white")
    fig.savefig(path.with_suffix(".svg"), dpi=220, facecolor="white")
    plt.close(fig)
    print(f"已生成 {path.name}", flush=True)


def colorbar(fig, pos, cmap, norm, caption, ticks=None, percent=False):
    axis = fig.add_axes(pos)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axis, orientation="horizontal", ticks=ticks)
    if percent:
        cbar.ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
    else:
        cbar.ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.3g}" if x < 1 else f"{x:,.0f}"))
    cbar.ax.tick_params(labelsize=9.5, length=2)
    cbar.outline.set_visible(False)
    cbar.set_label(caption, fontsize=10, labelpad=3)


def scale_bar(ax, bounds, km, offset=.78):
    x0, x1, y0, y1 = bounds
    x = x0 + (x1-x0)*offset
    y = y0 + (y1-y0)*.075
    ax.plot([x, x+km*1000], [y, y], lw=3.2, color="white", zorder=6, solid_capstyle="butt")
    ax.plot([x, x+km*1000], [y, y], lw=1.55, color=MUTED, zorder=7, solid_capstyle="butt")
    ax.text(x+km*500, y+(y1-y0)*.013, f"{km} 公里", ha="center", va="bottom", fontsize=8.5,
            color=MUTED, zorder=8, bbox={"fc": "white", "ec": "none", "alpha": .93, "pad": 1.1})


def state_paint(ax, shapes, data, field, status, cmap, norm):
    for code, poly in shapes.items():
        val, flag = data.loc[code, [field, status]]
        fill = cmap(norm(val)) if flag == "ok" and np.isfinite(val) else (LOW if flag == "low_support" else EMPTY)
        ax.add_collection(PatchCollection(patches(poly), facecolor=fill, edgecolor="white", linewidth=.53))
        if flag == "low_support":
            ax.add_collection(PatchCollection(patches(poly), facecolor="none", edgecolor="#79899a",
                                              linewidth=.32, hatch="///", zorder=3))


def inset(fig, geographic, data, field, status, cmap, norm, code, crs, position):
    transform = Transformer.from_crs(4326, crs, always_xy=True)
    poly = geographic[code]
    if code == "HI":
        poly = poly.intersection(shp.box(-161, 18.6, -154.4, 22.6))
    poly = shp.transform(poly, transform.transform, interleaved=False).simplify(1800, preserve_topology=True)
    lo_x, lo_y, hi_x, hi_y = poly.bounds
    ax = fig.add_axes(position)
    main_axis(ax, (lo_x, hi_x, lo_y, hi_y))
    state_paint(ax, {code: poly}, data, field, status, cmap, norm)
    ax.text(.5, -.18, {"AK": "阿拉斯加", "HI": "夏威夷"}[code], ha="center", va="top",
            transform=ax.transAxes, fontsize=8.8, color=MUTED)


def state_label(ax, poly, text, offset):
    anchor = poly.representative_point()
    ax.annotate(text, xy=(anchor.x, anchor.y), xytext=offset, textcoords="offset points", fontsize=9.25,
                ha="center", va="center", color=INK, zorder=6,
                bbox={"boxstyle": "round,pad=.28", "fc": "white", "ec": "#cbd5df", "alpha": .95},
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .7, "shrinkB": 1.5})


def state_maps(out, states, geographic, shapes):
    if not shapes:
        return
    maps, tables = out / "maps", out / "tables"
    shap = {k: v.simplify(1000, preserve_topology=True) for k, v in shapes.items()}
    stat = states["all"]
    sections = [
        ("01_state_records", "美国各州历史事故报告数量", "对数色阶 · 条", "records_n", "records_status",
         BLUE, colors.LogNorm(1000, 2_000_000), [1_000, 10_000, 100_000, 1_000_000], ["CA", "TX", "FL", "NY"]),
        ("02_state_high_share", "美国各州高交通影响等级事故占比", "三级与四级 / 有效等级",
         "high_share", "high_status", ORANGE, colors.Normalize(0, .60), [0, .15, .30, .45, .60], []),
        ("03_state_duration", "美国各州事故记录起止间隔中位数", "有效记录起止间隔 · 分钟",
         "duration_median_min", "duration_status", BLUE, colors.Normalize(0, 155), [0, 30, 60, 90, 120, 150], []),
        ("04_state_long_share", "美国各州长时事故记录占比", "超过 120 分钟 / 有效间隔",
         "long120_share", "duration_status", TEAL, colors.Normalize(0, .55), [0, .10, .20, .30, .40, .50], []),
    ]
    for stem, title, caption, col, status, cmap, norm, ticks, fixed in sections:
        support = stat[stat[status] == "ok"]
        if stem != "01_state_records" and len(support):
            maximum = float(support[col].max())
            if col.endswith("_share"):
                norm = colors.Normalize(0, max(norm.vmax, np.ceil(maximum*10)/10))
                ticks = np.arange(0, norm.vmax+.001, .10) if norm.vmax > ticks[-1]+.05 else ticks
            else:
                norm = colors.Normalize(0, max(norm.vmax, np.ceil(maximum/30)*30))
                ticks = list(np.arange(0, norm.vmax+.1, 30))
        fig = plt.figure(figsize=(12, 7))
        top_text(fig, title, "清洗后全历史记录 · 州归属沿用原表 · 美国本土等面积投影")
        ax = fig.add_axes([.10, .19, .81, .66])
        main_axis(ax)
        state_paint(ax, shap, stat, col, status, cmap, norm)
        scale_bar(ax, CONTIGUOUS, 500, offset=.12)
        labels = [code for code in fixed if code in shap and code in support.index]
        if not labels and len(support):
            labels = [code for code in
                      dict.fromkeys([support[col].idxmax(), support[col].idxmin(), "CA", "FL"])
                      if code in shap and code in support.index]
        offsets = {"CA": (-15, 30), "FL": (20, -22), "TX": (-5, -22), "NY": (18, 25)}
        for i, code in enumerate(labels):
            val = stat.loc[code, col]
            value = f"{val:.1%}" if col.endswith("_share") else (f"{val:,.0f}" if col == "records_n" else f"{val:.1f} 分")
            state_label(ax, shap[code], f"{code}  {value}", offsets.get(code, (3, 24 if i % 2 == 0 else -24)))
        insert_args = (fig, geographic, stat, col, status, cmap, norm)
        inset(*insert_args, "AK", 3338, [.095, .108, .108, .11])
        inset(*insert_args, "HI", "ESRI:102007", [.214, .108, .087, .09])
        colorbar(fig, [.374, .147, .34, .022], cmap, norm, caption, ticks, col.endswith("_share"))
        fig.legend(handles=[Patch(facecolor=EMPTY, label="无收录记录"),
                            Patch(facecolor=LOW, edgecolor="#79899a", hatch="///", label=f"分母少于 {STATE_MIN:,}")],
                   loc="center right", bbox_to_anchor=(.94, .141), frameon=False, fontsize=9.2)
        fig.text(.07, .035, "边界为美国人口普查局 2023 年制图边界。五个领地均无收录。插图分别投影和缩放，夏威夷显示主要岛屿。",
                 fontsize=9, color=MUTED)
        finish(fig, maps / stem)
        write_csv(tables, stem, stat.reset_index()[["state", "state_name", "records_n", "severity_valid_n",
                  "high_n", "duration_valid_n", "long120_n", status, *([] if col == "records_n" else [col])]])

    map_panels(
        maps / "05_source_coverage", shap,
        [(stat, f"source{i}_share", f"Source{i}") for i in (1, 2, 3)],
        "不同数据来源的州级覆盖差异", "全历史 · 各来源报告占该州全部报告的比例",
        "来源占比", "records_status", BLUE, 1, "州内总报告不足 1,000 条以纹理标记。浅色可含实际 0%。",
    )
    write_csv(tables, "05_source_coverage", stat.reset_index()[[
        "state", "state_name", "records_n", "records_status", "source1_n", "source1_share",
        "source2_n", "source2_share", "source3_n", "source3_share"]])
    limit = max(states[key].loc[states[key].high_status == "ok", "high_share"].max()
                for key in ("common_source1", "common_source2"))
    map_panels(
        maps / "06_matched_high_share", shap,
        [(states[f"common_source{i}"], "high_share", f"Source{i}") for i in (1, 2)],
        "同一时期、分来源的高影响等级占比", "2021 年 1–12 月 · 两个来源同期都有全国记录",
        "高影响事故占比", "high_status", ORANGE, max(.2, np.ceil(limit*10)/10),
        "每幅限定一个来源。共同月份内的州级收录强度仍可不同。纹理为该州该来源有效等级少于 1,000 条。",
    )
    cols = ["state", "state_name", "cohort", "records_n", "severity_valid_n", "high_n", "high_share", "high_status"]
    write_csv(tables, "06_matched_high_share",
              pd.concat([states[f"common_source{i}"].reset_index()[cols] for i in (1, 2)]))


def map_panels(path, shapes, parts, title, subtitle, cbar_label, status, cmap, vmax, foot):
    fig = plt.figure(figsize=(12, 6 if len(parts) == 3 else 6.2))
    top_text(fig, title, subtitle)
    norm = colors.Normalize(0, vmax)
    w = .27 if len(parts) == 3 else .41
    gap = .027 if len(parts) == 3 else .035
    start = (1-len(parts)*w-(len(parts)-1)*gap)/2
    for i, (data, field, label) in enumerate(parts):
        left = start + i*(w+gap)
        ax = fig.add_axes([left, .21, w, .57])
        main_axis(ax)
        state_paint(ax, shapes, data, field, status, cmap, norm)
        fig.text(left+w/2, .78 if len(parts) == 2 else .72, label, ha="center", fontsize=13, weight="bold")
    colorbar(fig, [.31, .151, .38, .025], cmap, norm, cbar_label, np.arange(0, vmax+.001, .2), True)
    fig.legend(handles=[Patch(facecolor=EMPTY, label="无数据"), Patch(facecolor=LOW, edgecolor="#79899a",
                            hatch="///", label="低样本")], loc="lower right", bbox_to_anchor=(.94, .128),
               frameon=False, fontsize=9.2)
    fig.text(.07, .046, foot, fontsize=9, color=MUTED)
    finish(fig, path)


def draw_grid(ax, frame, km, col, cmap, norm, denominator=None, min_n=1, raster=False):
    data = frame[frame[col].notna() & ((frame[col] > 0) if denominator is None else True)]
    d = km * 1000
    corner = d * data[["ix", "iy"]].to_numpy()
    vertices = corner[:, None, :] + np.array([[0, 0], [d, 0], [d, d], [0, d]])
    shades = cmap(norm(data[col].to_numpy()))
    if denominator is not None:
        shades[data[denominator] < min_n] = colors.to_rgba(LOW)
    grid = PolyCollection(vertices, facecolors=shades, edgecolors="none", antialiaseds=False,
                          rasterized=raster, zorder=3)
    ax.add_collection(grid)


def with_bounds(frame, km, bounds):
    d = km * 1000
    x0, x1, y0, y1 = bounds
    return frame[((frame.ix+1)*d > x0) & (frame.ix*d < x1) & ((frame.iy+1)*d > y0) & (frame.iy*d < y1)]


def hotspot_figures(out, grid20, grid5, local, shapes):
    tables, figures = out / "tables", out / "figures"
    shap = {k: v.simplify(1400, preserve_topology=True) for k, v in shapes.items()}
    outline = "EPSG:5070 · 美国本土 · 纯描述性聚合"
    land_note = ("浅灰底为无着色记录格网的州界底图。" if shap else "本次运行缺少州界底图。")
    log_ticks = [.01, .1, 1, 10, 100, 1000]
    density_max = max(1000, grid5.records_per_km2.max(), grid20.records_per_km2.max())
    density = colors.LogNorm(1/400, density_max)

    fig = plt.figure(figsize=(12, 7))
    top_text(fig, "美国本土历史事故记录密度", f"20 公里等面积格网 · 逐格汇总全部纳入记录 · {outline}")
    ax = fig.add_axes([.09, .19, .82, .66])
    main_axis(ax)
    base(ax, shap)
    draw_grid(ax, grid20, 20, "records_per_km2", BLUE, density)
    outlines(ax, shap)
    scale_bar(ax, CONTIGUOUS, 500, offset=.12)
    colorbar(fig, [.30, .128, .40, .025], BLUE, density, "记录 / 平方公里（对数色阶）", log_ticks)
    fig.text(.07, .047, f"面积采用完整 400 平方公里网格。{land_note}历史数据覆盖截至 2023 年 3 月。",
             fontsize=9.8, color=MUTED)
    finish(fig, figures / "07_grid_density")

    for stem, title, numerator, denominator, metric, cmap in [
        ("08_grid_high", "美国本土高影响事故记录热点", "high_n", "severity_valid_n", "high", ORANGE),
        ("09_grid_long", "美国本土长时事故记录热点", "long120_n", "duration_valid_n", "long120", TEAL),
    ]:
        fig = plt.figure(figsize=(13, 5.7))
        top_text(fig, title, f"20 公里等面积格网 · {'三级或四级' if metric == 'high' else '记录起止间隔超过 120 分钟'} · {outline}")
        nonzero = grid20[numerator].max()
        norm_n = colors.LogNorm(1, max(2, nonzero))
        norm_share = colors.Normalize(0, 1)
        for i, (col, norm, caption, den) in enumerate([
            (numerator, norm_n, "报告数量", None), (metric+"_share", norm_share, "有效样本中的占比", denominator),
        ]):
            left = .065 + i*.46
            ax = fig.add_axes([left, .215, .41, .55])
            main_axis(ax)
            base(ax, shap)
            draw_grid(ax, grid20, 20, col, cmap, norm, den, GRID_MIN)
            outlines(ax, shap)
            fig.text(left+.205, .79, caption, ha="center", fontsize=13, weight="bold")
            colorbar(fig, [left+.065, .145, .28, .024], cmap, norm,
                     "条（对数色阶）" if den is None else "占比",
                     [10**n for n in range(1+int(np.log10(max(1, nonzero))))] if den is None else [0, .25, .5, .75, 1],
                     den is not None)
        fig.text(.07, .043, f"中灰格表示右图有效样本少于 {GRID_MIN} 条。{land_note}两幅图的单位与分母分别读取。",
                 fontsize=9.2, color=MUTED)
        finish(fig, figures / stem)

    fig = plt.figure(figsize=(12.5, 10))
    top_text(fig, "四大地区代表城市周边的历史事故记录密度", "各普查大区按有效格网记录选取记录最多的州×城市 · 5 公里等面积格网 · 同一色阶")
    for i, (_, spot) in enumerate(local.iterrows()):
        cx, cy = float(spot.center_x), float(spot.center_y)
        half_w, half_h = spot.half_width_km*1000, spot.half_height_km*1000
        bounds = cx-half_w, cx+half_w, cy-half_h, cy+half_h
        left = .095 + (i % 2)*.43
        bottom = .51 - (i // 2)*.36
        ax = fig.add_axes([left, bottom, .38, .306])
        data = with_bounds(grid5, 5, bounds)
        selected_shapes = {code: poly for code, poly in shap.items()
                           if poly.intersects(shp.box(bounds[0], bounds[2], bounds[1], bounds[3]))}
        main_axis(ax, bounds)
        ax.set_facecolor("white")
        base(ax, selected_shapes)
        draw_grid(ax, data, 5, "records_per_km2", BLUE, density)
        outlines(ax, selected_shapes)
        scale_bar(ax, bounds, 15)
        ax.plot(cx, cy, marker="+", ms=8, mew=1.7, color="#db6b23", zorder=8)
        fig.text(left+.19, bottom+.329, f"{spot.region} · {spot.city}, {spot.state}",
                 ha="center", fontsize=13, weight="bold")
        write_csv(tables, f"10_local_{spot.area_id}", data.reset_index())
    colorbar(fig, [.31, .091, .38, .020], BLUE, density, "记录 / 平方公里（对数色阶）", log_ticks)
    fig.text(.07, .026, "十字为该州×城市记录坐标均值。每幅同为 150×110 公里窗口。窗口可跨州并纳入相邻城市记录。",
             color=MUTED, fontsize=9.5)
    finish(fig, figures / "10_local_hotspots")

    fig = plt.figure(figsize=(13, 5.7))
    top_text(fig, "网格尺度如何影响看到的热点", "等面积格网同源嵌套 · 每个 20 公里格包含 16 个 5 公里格 · 两幅使用相同对数色阶")
    for i, (km, data) in enumerate(((20, grid20), (5, grid5))):
        left = .065 + i*.46
        ax = fig.add_axes([left, .215, .41, .55])
        main_axis(ax)
        base(ax, shap)
        draw_grid(ax, data, km, "records_per_km2", BLUE, density, raster=km == 5)
        outlines(ax, shap)
        fig.text(left+.205, .79, f"{km} 公里 · {len(data):,} 个有记录格", ha="center", fontsize=13, weight="bold")
    colorbar(fig, [.30, .145, .40, .025], BLUE, density, "记录 / 平方公里（对数色阶）", log_ticks)
    fig.text(.07, .043, "格网面积进入密度分母。细格更易显示局地集中，大格更适合全国概览。两图输出范围相同。",
             color=MUTED, fontsize=9.5)
    finish(fig, figures / "11_scale_comparison")


def state_comparison_figure(out, stat):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=.09, right=.95, top=.78, bottom=.19, wspace=.32)
    top_text(fig, "州级事故报告数量与影响占比",
             "每个点表示一个有效样本不少于 1,000 条的州或地区 · 横轴使用对数色阶")
    chosen = stat.loc[stat.records_n >= STATE_MIN]
    for ax, rate, ncol, label, cmap in zip(axes, ["high_share", "long120_share"],
                                         ["severity_valid_n", "duration_valid_n"],
                                         ["高影响事故占比", "超过 120 分钟比例"], [ORANGE, TEAL]):
        panel = chosen[chosen[ncol] >= STATE_MIN]
        ax.scatter(panel.records_n, panel[rate], c=panel[rate], cmap=cmap, s=36, alpha=.9,
                   edgecolors="#69768b", linewidth=.45)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:,.0f} 千"))
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
        ax.set(xlabel="事故报告数量（条）", ylabel=label)
        ax.grid(alpha=.20, zorder=0)
        for i, code in enumerate(dict.fromkeys(["CA", "FL", panel[rate].idxmax(), panel[rate].idxmin()])):
            if code in panel.index:
                offset = (-13, 7) if code in {"CA", "FL"} else (7, 5 if i % 2 == 0 else -10)
                ax.annotate(code, (panel.loc[code, "records_n"], panel.loc[code, rate]),
                            textcoords="offset points", xytext=offset, fontsize=9, color=INK)
    fig.text(.07, .051, "占比沿用各州原有的来源和年份构成。间隔使用清洗后有效记录，超过 24 小时的原始间隔已置空。",
             fontsize=9.5, color=MUTED)
    finish(fig, out / "figures" / "12_volume_vs_share")
