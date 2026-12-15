import React, { useEffect, useRef, useState } from "react";
import Scenario from "./Scenario";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  NavLink,
  useLocation,
  useNavigate,
  useSearchParams,
} from "react-router-dom";
import * as echarts from "echarts";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import {
  Activity,
  ArrowUpRight,
  ArrowRight,
  Layers,
  MapPin,
  Maximize2,
  RotateCcw,
  Download,
  Info,
  ChevronRight,
  Search,
  SlidersHorizontal,
  X,
  Check,
  Database,
  Globe2,
  PanelLeftClose,
  Play,
  AlertCircle,
} from "lucide-react";
import "./style.css";
type Row = Record<string, any>;
const fmt = (n: any, d = 0) =>
  n == null
    ? "—"
    : Number(n).toLocaleString("en-US", { maximumFractionDigits: d });
const pct = (n: any) => (n == null ? "—" : `${(n * 100).toFixed(1)}%`);
async function api(path: string, body?: any) {
  const r = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const v = await r.json();
  if (!r.ok)
    throw Error(
      typeof v.detail === "string" ? v.detail : v.detail?.message || "请求失败",
    );
  return v;
}
function useData(path: string) {
  const [data, set] = useState<any>(null),
    [error, err] = useState(""),
    [tick, reload] = useState(0);
  useEffect(() => {
    let active = true;
    err("");
    api(path)
      .then((x) => active && set(x))
      .catch((e) => active && err(e.message));
    return () => {
      active = false;
    };
  }, [path, tick]);
  return { data, error, retry: () => reload(tick + 1) };
}
function download(data: any, name = "traffic-statistics.json") {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}
function ErrorBox({ message, retry }: { message: string; retry?: () => void }) {
  return (
    <div className="empty">
      <AlertCircle size={26} />
      <h3>{message}</h3>
      {retry && <button onClick={retry}>重新加载</button>}
    </div>
  );
}
function Chart({
  title,
  option,
  height = 220,
  subtitle,
}: {
  title: string;
  option: any;
  height?: number;
  subtitle?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inst = useRef<any>(null);
  useEffect(() => {
    if (!ref.current) return;
    const c = echarts.init(ref.current, "dark");
    inst.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      c.dispose();
    };
  }, []);
  useEffect(() => {
    inst.current?.setOption(
      {
        backgroundColor: "transparent",
        color: ["#38bdf8", "#2dd4bf", "#a78bfa", "#f97366"],
        textStyle: {
          fontFamily: "Inter, Microsoft YaHei, sans-serif",
          fontSize: 12,
          color: "#94a7be",
        },
        tooltip: {
          trigger: "axis",
          confine: true,
          backgroundColor: "#152438",
          borderColor: "#31445c",
          textStyle: { color: "#e7effa" },
        },
        grid: { left: 12, right: 18, top: 20, bottom: 30, containLabel: true },
        ...option,
      },
      true,
    );
  }, [option]);
  return (
    <section className="chart panel">
      <header>
        <div>
          <h3>{title}</h3>
          {subtitle && <small>{subtitle}</small>}
        </div>
        <button
          className="icon ghost"
          title="导出图表 PNG"
          onClick={() => {
            const a = document.createElement("a");
            a.href = inst.current.getDataURL({
              pixelRatio: 2,
              backgroundColor: "#0d1728",
            });
            a.download = title + ".png";
            a.click();
          }}
        >
          <Download size={14} />
        </button>
      </header>
      <div ref={ref} style={{ height }} role="img" aria-label={title} />
    </section>
  );
}
const axis = {
  axisLine: { lineStyle: { color: "#26364d" } },
  splitLine: { lineStyle: { color: "#1a2a3e" } },
  axisLabel: {
    color: "#8ba0b9",
    formatter: (v: any) =>
      typeof v === "number" && v >= 10000
        ? fmt(v / 10000, 1) + "万"
        : String(v),
  },
};
const line = (rows: Row[], key: string) => ({
  xAxis: { type: "category", data: rows.map((r) => r[key]), ...axis },
  yAxis: {
    type: "value",
    ...axis,
    axisLabel: {
      formatter: (v: number) => (v >= 10000 ? Math.round(v / 10000) + "万" : v),
    },
  },
  series: [
    {
      type: "line",
      smooth: true,
      symbol: "none",
      lineStyle: { width: 2 },
      areaStyle: {
        color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
          { offset: 0, color: "#38bdf83a" },
          { offset: 1, color: "#38bdf800" },
        ]),
      },
      data: rows.map((r) => r.n),
    },
  ],
});
const bars = (labels: string[], values: any[], horizontal = false) => ({
  xAxis: horizontal
    ? { type: "value", ...axis }
    : {
        type: "category",
        data: labels,
        ...axis,
        axisLabel: { interval: 0, rotate: labels.length > 8 ? 35 : 0 },
      },
  yAxis: horizontal
    ? { type: "category", data: labels, ...axis, inverse: true }
    : { type: "value", ...axis },
  series: [
    {
      type: "bar",
      barMaxWidth: 22,
      itemStyle: { borderRadius: 3 },
      data: values,
    },
  ],
});
const metrics: Record<
  string,
  { label: string; unit: string; format: (n: any) => string }
> = {
  n: { label: "历史报告数量", unit: "条 · 分段色阶", format: fmt },
  density: {
    label: "报告数量密度",
    unit: "条 / km²",
    format: (n) => fmt(n, 2),
  },
  high_share: { label: "三级及四级占比", unit: "等级有效报告", format: pct },
  median: {
    label: "记录起止间隔中位数",
    unit: "分钟 · 有效时长",
    format: (n) => fmt(n, 1),
  },
  long60_share: {
    label: "超过 60 分钟占比",
    unit: "有效时长报告",
    format: pct,
  },
  long120_share: {
    label: "超过 120 分钟占比",
    unit: "有效时长报告",
    format: pct,
  },
};
function MapView({
  layer = "states",
  metric = "n",
  selected,
  onSelect,
  opacity = 0.85,
  reset = 0,
}: {
  layer?: string;
  metric?: string;
  selected?: string;
  onSelect?: (id: string) => void;
  opacity?: number;
  reset?: number;
}) {
  const el = useRef<HTMLDivElement>(null),
    map = useRef<maplibregl.Map | null>(null),
    select = useRef(onSelect);
  select.current = onSelect;
  const [err, setErr] = useState("");
  const geo = useRef<any>(null);
  const [loaded, setLoaded] = useState(0);
  const [hover, setHover] = useState<Row | null>(null);
  useEffect(() => {
    if (!el.current) return;
    let m: maplibregl.Map;
    try {
      m = new maplibregl.Map({
        container: el.current,
        style: {
          version: 8,
          sources: {},
          layers: [
            {
              id: "background",
              type: "background",
              paint: { "background-color": "#0a1422" },
            },
          ],
        },
        center: [-98, 38],
        zoom: 3.2,
        minZoom: 1,
        maxZoom: 13,
        attributionControl: false,
      });
      map.current = m;
      m.addControl(
        new maplibregl.NavigationControl({ showCompass: false }),
        "bottom-right",
      );
      m.on("load", () => setLoaded(1));
      m.on("click", (e) => {
        const f = m.queryRenderedFeatures(e.point, {
          layers: m.getLayer("data") ? ["data"] : [],
        })[0];
        select.current?.(String(f?.properties?.state || ""));
      });
      m.on("mousemove", (e) => {
        const f = m.queryRenderedFeatures(e.point, {
          layers: m.getLayer("data") ? ["data"] : [],
        })[0];
        m.getCanvas().style.cursor = f ? "pointer" : "";
        setHover(f?.properties || null);
      });
      const ro = new ResizeObserver(() => {
        m.resize();
        if (geo.current)
          m.fitBounds(
            [
              [-126, 24],
              [-66, 50],
            ],
            { padding: 35, duration: 0 },
          );
      });
      ro.observe(el.current);
      return () => {
        ro.disconnect();
        m.remove();
      };
    } catch (e) {
      setErr("地图初始化失败，请检查 WebGL 支持。");
    }
  }, []);
  useEffect(() => {
    if (!loaded) return;
    let active = true;
    setLoaded(1);
    setErr("");
    api(layer === "states" ? "spatial/states" : "spatial/grids?layer=" + layer)
      .then((g) => {
        if (!active) return;
        const m = map.current!;
        geo.current = g;
        if (m.getSource("geo"))
          (m.getSource("geo") as maplibregl.GeoJSONSource).setData(g);
        else {
          m.addSource("geo", { type: "geojson", data: g });
          m.addLayer({
            id: "data",
            type: "fill",
            source: "geo",
            paint: { "fill-color": "#1a445c", "fill-opacity": 0.85 },
          });
          m.addLayer({
            id: "outline",
            type: "line",
            source: "geo",
            paint: {
              "line-color": "#436278",
              "line-width": 0.65,
              "line-opacity": 0.6,
            },
          });
          m.addLayer({
            id: "selected",
            type: "line",
            source: "geo",
            filter: ["==", "state", "__none"],
            paint: { "line-color": "#70ddff", "line-width": 2 },
          });
        }
        setLoaded((x) => x + 1);
        if (layer !== "states" && layer !== "grid20") {
          const b = new maplibregl.LngLatBounds();
          g.features.forEach((f: Row) =>
            f.geometry.coordinates[0].forEach((p: [number, number]) =>
              b.extend(p),
            ),
          );
          m.fitBounds(b, { padding: 55, duration: 600 });
        } else
          m.fitBounds(
            [
              [-126, 24],
              [-66, 50],
            ],
            { padding: 35, duration: 500 },
          );
      })
      .catch((e) => active && setErr(e.message));
    return () => {
      active = false;
    };
  }, [layer, loaded > 0]);
  useEffect(() => {
    const m = map.current;
    if (!m?.getLayer("data")) return;
    const vals = geo.current.features
      .map((f: Row) => f.properties[metric])
      .filter((x: any) => x != null);
    const max = Math.max(...vals, 1);
    const color: any = [
      "interpolate",
      ["linear"],
      ["coalesce", ["get", metric], 0],
      0,
      "#142b3d",
      metric === "n" || metric === "density"
        ? Math.max(1, max * 0.01)
        : max * 0.2,
      "#20506a",
      max * 0.45,
      "#248daa",
      max,
      "#60d5d9",
    ];
    m.setPaintProperty("data", "fill-color", [
      "case",
      ["==", ["get", metric], null],
      "#343b47",
      color,
    ] as any);
    m.setPaintProperty(
      "data",
      "fill-opacity",
      layer === "states"
        ? opacity
        : ([
            "case",
            [
              "<",
              [
                "coalesce",
                ["get", metric === "high_share" ? "severity_n" : "duration_n"],
                0,
              ],
              layer === "grid20" ? 100 : 30,
            ],
            Math.max(0.18, opacity * 0.45),
            opacity,
          ] as any),
    );
    m.setFilter("selected", ["==", "state", selected || "__none"]);
    if (selected && layer === "states") {
      const f = geo.current.features.find(
        (f: Row) => f.properties.state === selected,
      );
      if (f) {
        const b = new maplibregl.LngLatBounds();
        const scan = (c: any) => {
          if (typeof c[0] === "number") b.extend(c);
          else c.forEach(scan);
        };
        scan(f.geometry.coordinates);
        m.fitBounds(b, { padding: 50, maxZoom: 7, duration: 600 });
      }
    }
  }, [metric, selected, opacity, loaded]);
  useEffect(() => {
    map.current?.fitBounds(
      [
        [-126, 24],
        [-66, 50],
      ],
      { padding: 35, duration: 400 },
    );
  }, [reset]);
  return (
    <div className="map-wrap" data-ready={loaded > 1 ? "true" : "false"}>
      <div className="map-canvas" ref={el} />
      <div className="map-top">
        <span className="eyebrow">
          <span className="dot" /> HISTORICAL GEOGRAPHY
        </span>
        <h3>
          {layer === "states"
            ? "美国历史报告分布"
            : layer === "grid20"
              ? "全国 20 km 热点格网"
              : "局部 5 km 精细格网"}
        </h3>
        <p>
          离线州界 · WGS84 ·{" "}
          {layer === "states" ? "全历史范围" : "等面积投影聚合"}
        </p>
      </div>
      {hover && (
        <div className="map-tooltip">
          <b>
            {hover.name_cn
              ? hover.name_cn + " / " + hover.name
              : hover.name || "格网 " + hover.id}
          </b>
          <span>
            {metrics[metric].label}{" "}
            <strong>{metrics[metric].format(hover[metric])}</strong>
          </span>
          <span>实际报告 {fmt(hover.n)} 条</span>
          {((layer === "grid20" &&
            (hover[metric === "high_share" ? "severity_n" : "duration_n"] ||
              0) < 100) ||
            (layer !== "states" &&
              layer !== "grid20" &&
              (hover[metric === "high_share" ? "severity_n" : "duration_n"] ||
                0) < 30)) && <em>低样本 · 谨慎解释</em>}
        </div>
      )}
      <div className="map-legend">
        <span>{metrics[metric].label}</span>
        <div className="gradient" />
        <small>
          低 <span>{metrics[metric].unit}</span> 高
        </small>
      </div>
      <small className="support-key">灰色：无数据 · 格网浅色：低样本</small>
      <div className="map-credit">
        US Census Bureau · 2023 州界 / 清洗表重新聚合
      </div>
      {err && (
        <div className="map-error">
          <ErrorBox message={err} />
        </div>
      )}
    </div>
  );
}
function Stats({ data }: { data: Row }) {
  return (
    <div className="stats">
      {[
        ["历史事故报告", fmt(data.n), "全量清洗表；不代表完整事故收录"],
        ["覆盖州 / 地区", fmt(data.states?.length), "以清洗表 state 字段为准"],
        [
          "三级及四级占比",
          pct(data.high_share),
          `等级有效分母 ${fmt(data.severity_n)}；排序目标单独使用四级`,
        ],
        [
          "记录间隔中位数",
          fmt(data.median, 1) + " min",
          `0<T≤1440 分钟；有效分母 ${fmt(data.duration_n)}`,
        ],
      ].map(([l, v, t]) => (
        <div title={t} key={l}>
          <label>
            {l}
            <Info size={12} />
          </label>
          <strong>{v}</strong>
          <small>{t.split("；")[0]}</small>
        </div>
      ))}
    </div>
  );
}
function Overview({ o }: { o: Row }) {
  const navigate = useNavigate();
  const [tab, setTab] = useState("时间规律");
  return (
    <>
      <div className="intro">
        <div>
          <span className="eyebrow">US TRAFFIC ACCIDENT ANALYTICS / 01</span>
          <h1>
            从历史报告，理解交通影响<span className="accent">。</span>
          </h1>
          <p>
            交通事故的时空分布与交通影响预测 <span className="divider">/</span>{" "}
            数据认知 → 空间探索 → 研究验证
          </p>
        </div>
        <span className="range">
          <Database size={15} />
          {o.range.join(" — ")}
          <small>历史数据集</small>
        </span>
      </div>
      <Stats data={o} />
      <div className="overview-grid">
        <section className="panel map-panel">
          <MapView onSelect={(s) => s && navigate("/explorer?state=" + s)} />
          <button className="map-link" onClick={() => navigate("/explorer")}>
            进入时空探索 <ArrowUpRight size={16} />
          </button>
        </section>
        <div className="side-charts">
          <Chart
            title="历史报告趋势"
            subtitle="月度报告数量 · 全量来源"
            height={172}
            option={line(o.monthly, "month")}
          />
          <Chart
            title="交通影响等级"
            subtitle={`有效等级样本 ${fmt(o.severity_n)}`}
            height={150}
            option={{
              tooltip: { trigger: "item" },
              legend: { bottom: 0, textStyle: { color: "#a5b4ca" } },
              series: [
                {
                  type: "pie",
                  radius: ["48%", "72%"],
                  center: ["50%", "43%"],
                  label: { show: false },
                  data: Object.entries(o.severity_counts).map(([k, v]) => ({
                    name: k + " 级",
                    value: v,
                  })),
                },
              ],
            }}
          />
          <div className="insight">
            <span className="eyebrow">READ THE DATA</span>
            <p>
              报告数量反映收录与覆盖。
              <br />
              缺少车流暴露量，不能解释为事故发生概率。
            </p>
            <ArrowUpRight size={18} />
          </div>
        </div>
      </div>
      <div className="section-tabs">
        {["时间规律", "气象关联", "记录间隔与来源"].map((t) => (
          <button
            className={tab === t ? "active" : ""}
            onClick={() => setTab(t)}
            key={t}
          >
            {t}
          </button>
        ))}
        <span>可交互图表 · 支持 PNG 导出</span>
      </div>
      <div className="chart-grid">
        {tab === "时间规律" ? (
          <>
            <Chart
              title="星期 × 当地小时"
              height={240}
              option={{
                tooltip: {
                  formatter: (p: any) =>
                    `${["周一", "周二", "周三", "周四", "周五", "周六", "周日"][p.value[1]]} ${p.value[0]}:00<br/>${fmt(p.value[2])} 条报告`,
                },
                grid: { left: 45, right: 15, bottom: 45, top: 10 },
                xAxis: {
                  type: "category",
                  data: Array.from({ length: 24 }, (_, i) => i),
                  ...axis,
                },
                yAxis: {
                  type: "category",
                  data: [
                    "周一",
                    "周二",
                    "周三",
                    "周四",
                    "周五",
                    "周六",
                    "周日",
                  ],
                  ...axis,
                },
                visualMap: {
                  show: false,
                  min: 0,
                  max: Math.max(...o.heat.map((r: Row) => r.n)),
                  inRange: { color: ["#11283c", "#206383", "#59d5d6"] },
                },
                series: [
                  {
                    type: "heatmap",
                    data: o.heat.map((r: Row) => [r.hour, r.dow, r.n]),
                  },
                ],
              }}
            />
            <Chart
              title="24 小时报告分布"
              subtitle="当地时间 · 数量不代表风险"
              height={240}
              option={line(o.hourly, "hour")}
            />
            <Chart
              title="州级报告数量排名"
              height={240}
              option={bars(
                [...o.states]
                  .sort((a, b) => b.n - a.n)
                  .slice(0, 10)
                  .map((s) => s.state),
                [...o.states]
                  .sort((a, b) => b.n - a.n)
                  .slice(0, 10)
                  .map((s) => s.n),
                true,
              )}
            />
          </>
        ) : tab === "气象关联" ? (
          <>
            <Chart
              title="已记录的气象条件"
              height={260}
              option={bars(
                o.weather.slice(0, 8).map((r: Row) => r.weather_condition),
                o.weather.slice(0, 8).map((r: Row) => r.n),
                true,
              )}
            />
            {[
              ["temperature_c", "温度 / °C"],
              ["humidity_pct", "湿度 / %"],
              ["visibility_km", "能见度 / km"],
              ["wind_speed_kmh", "风速 / km/h"],
            ].map(([k, t]) => (
              <Chart
                key={k}
                title={t}
                subtitle={`有效 ${fmt(o.histograms[k].valid_n)} · 图内 ${fmt(o.histograms[k].plotted_n)}；区间外不计入柱图`}
                option={bars(o.histograms[k].labels, o.histograms[k].values)}
              />
            ))}
          </>
        ) : (
          <>
            <Chart
              title="记录起止间隔 / 分钟"
              subtitle="有效正值 ≤1440 分钟，不代表恢复时间"
              option={bars(
                o.histograms.duration_min.labels,
                o.histograms.duration_min.values,
              )}
            />
            <Chart
              title="数据来源构成"
              option={bars(
                Object.keys(o.source_counts),
                Object.values(o.source_counts),
              )}
            />
          </>
        )}
      </div>
    </>
  );
}
function Explorer({ o, meta }: { o: Row; meta: Row }) {
  const [params, set] = useSearchParams();
  const state = params.get("state") || "";
  const layer = [
      "states",
      "grid20",
      ...meta.windows.map((w: Row) => w.id),
    ].includes(params.get("layer"))
      ? params.get("layer")!
      : "states",
    metric = Object.keys(metrics).includes(params.get("metric") || "")
      ? params.get("metric")!
      : "n",
    opacity = Number(params.get("opacity") || 0.85);
  function patch(values: Record<string, string>) {
    set((prev) => {
      const next = new URLSearchParams(prev);
      Object.entries(values).forEach(([k, v]) => next.set(k, v));
      return next;
    });
  }
  const setLayer = (v: string) => patch({ layer: v }),
    setMetric = (v: string) => patch({ metric: v }),
    setOpacity = (v: number) => patch({ opacity: String(v) });
  const [collapsed, collapse] = useState(false),
    [reset, re] = useState(0);
  const s = o.states.find((s: Row) => s.state === state);
  const nav = useNavigate();
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">SPATIAL EXPLORER / 02</span>
          <h1>每一份报告，都有空间坐标</h1>
        </div>
        <span className="badge">全历史空间聚合 · 无时间分片</span>
      </div>
      <div className={"explorer " + (collapsed ? "collapsed" : "")}>
        <aside className="panel controls">
          <header>
            <h3>
              <Layers size={16} /> 空间工作台
            </h3>
            <button
              className="icon"
              onClick={() => collapse(true)}
              title="折叠控制面板"
            >
              <PanelLeftClose size={16} />
            </button>
          </header>
          <label>空间图层</label>
          <select
            value={layer}
            onChange={(e) =>
              patch({
                layer: e.target.value,
                metric:
                  e.target.value === "states" && metric === "density"
                    ? "n"
                    : metric,
              })
            }
          >
            <option value="states">州级分布 / States</option>
            <option value="grid20">全国热点 / 20 km</option>
            {meta.windows.map((w: Row) => (
              <option value={w.id} key={w.id}>
                {w.label} / 5 km
              </option>
            ))}
          </select>
          <label>分析指标</label>
          <div className="metric-list">
            {Object.entries(metrics)
              .filter(([k]) => k !== "density" || layer !== "states")
              .map(([k, v]) => (
                <button
                  key={k}
                  className={metric === k ? "active" : ""}
                  onClick={() => setMetric(k)}
                >
                  {v.label}
                  {metric === k && <Check size={14} />}
                </button>
              ))}
          </div>
          <label>
            <Search size={14} /> 州名称 / 代码搜索
          </label>
          <select
            aria-label="地区选择"
            value={state}
            onChange={(e) => patch({ state: e.target.value })}
          >
            <option value="">全美视角</option>
            {o.states.map((s: Row) => (
              <option value={s.state} key={s.state}>
                {s.state} · {s.name_cn} / {s.name}
              </option>
            ))}
          </select>
          <label>
            图层透明度 <span>{Math.round(opacity * 100)}%</span>
          </label>
          <input
            aria-label="透明度"
            type="range"
            min=".15"
            max="1"
            step=".05"
            value={opacity}
            onChange={(e) => setOpacity(+e.target.value)}
          />
          <p className="note">
            20 km 有效分母 &lt;100、5 km &lt;30
            标记低样本。格网指标独立计算，未平均比例或中位数。
          </p>
          <button
            onClick={() => {
              set({});
              re(reset + 1);
            }}
          >
            <RotateCcw size={14} />
            全国视角
          </button>
        </aside>
        <section className="panel explorer-map">
          {collapsed && (
            <button className="show-controls" onClick={() => collapse(false)}>
              <SlidersHorizontal size={15} /> 控制面板
            </button>
          )}
          <MapView
            layer={layer}
            metric={metric}
            opacity={opacity}
            selected={state}
            onSelect={(s) => patch({ state: s })}
            reset={reset}
          />
        </section>
        <aside className="panel region">
          <span className="eyebrow">REGION INSIGHTS</span>
          <h2>
            {state || "全美"} <small>{s ? "已锁定区域" : "州级统计"}</small>
          </h2>
          <div className="region-value">
            <strong>{fmt((s || o).n)}</strong>
            <span>历史事故报告</span>
          </div>
          {[
            ["三级及四级占比", pct((s || o).high_share)],
            ["记录间隔中位数", fmt((s || o).median, 1) + " 分钟"],
            ["超过 120 分钟", pct((s || o).long120_share)],
          ].map(([k, v]) => (
            <div className="detail-row" key={k}>
              <span>{k}</span>
              <b>{v}</b>
            </div>
          ))}
          <Chart
            title="等级构成"
            height={160}
            option={bars(
              Object.keys((s || o).severity_counts).map((k) => k + "级"),
              Object.values((s || o).severity_counts),
            )}
          />
          <p className="note">
            侧栏统计为{state || "全美"}
            完整州级范围；局部格网使用地图悬停查看，不与侧栏混用。
          </p>
          <button
            className="primary"
            onClick={() => nav("/historical?state=" + (state || "CA"))}
          >
            探索历史条件 <ArrowRight size={14} />
          </button>
        </aside>
      </div>
    </>
  );
}
function Result({ r, title }: { r: Row; title: string }) {
  const raw = r.data;
  const d =
    raw.interval_quartiles_minutes !== undefined
      ? {
          ...raw,
          severity_n: raw.n,
          median: raw.interval_quartiles_minutes?.[1] ?? null,
          quartiles: raw.interval_quartiles_minutes,
        }
      : raw;
  return (
    <section className="panel result">
      <span className="eyebrow">HISTORICAL COHORT</span>
      <h2>{title}</h2>
      <div className="result-n">
        {fmt(d.n)}
        <small> 匹配报告</small>
      </div>
      <div className="detail-row">
        <span>等级 / 时长有效样本</span>
        <b>
          {fmt(d.severity_n)} / {fmt(d.duration_n)}
        </b>
      </div>
      <Chart
        title="交通影响等级分布"
        subtitle={d.severity_n < 30 ? "低样本：仅展示计数" : "有效等级占比 / %"}
        option={bars(
          ["1级", "2级", "3级", "4级"],
          [1, 2, 3, 4].map((k) =>
            d.severity_n < 30
              ? d.severity_counts[k] || 0
              : ((d.severity_counts[k] || 0) / d.severity_n) * 100,
          ),
        )}
        height={150}
      />
      <Chart
        title="短 / 中 / 长记录间隔"
        subtitle={
          d.duration_n < 30
            ? "低样本：仅展示计数"
            : "有效时长占比 / % · ≤60 / (60,120] / >120 分钟"
        }
        option={bars(
          ["短", "中", "长"],
          Object.values(d.duration_counts).map((v: any) =>
            d.duration_n < 30 ? v : (v / d.duration_n) * 100,
          ),
        )}
        height={150}
      />
      <div className="detail-row">
        <span>样本支持程度</span>
        <b>
          {d.severity_n < 30 || d.duration_n < 30
            ? "低样本：仅展示支持的计数"
            : "等级与时长均 ≥30"}
        </b>
      </div>
      <div className="detail-row">
        <span>中位数（分钟）</span>
        <b>{fmt(d.median, 1)}</b>
      </div>
      <div className="detail-row">
        <span>四分位区间（分钟）</span>
        <b>
          {d.quartiles
            ? d.quartiles.map((x: number) => fmt(x, 1)).join(" / ")
            : "低样本 · 隐藏"}
        </b>
      </div>
      <div className="detail-row">
        <span>来源构成</span>
        <b>
          {Object.entries(d.source_counts)
            .map(([k, v]) => `${k}: ${fmt(v)}`)
            .join(" / ")}
        </b>
      </div>
      <p className="note">{r.scope}</p>
    </section>
  );
}
function Historical({ meta }: { meta: Row }) {
  const [params, set] = useSearchParams();
  const initial = {
    state: params.get("state") || "CA",
    month: params.get("month") || "2023-03",
    day_type: params.get("day_type") || "weekday",
    hour_start: Number(params.get("hour_start") || 16),
  };
  const [a, A] = useState(initial),
    [b, B] = useState({ ...initial, day_type: "weekend" }),
    [results, R] = useState<any>(null),
    [err, E] = useState(""),
    [busy, S] = useState(false),
    [history, H] = useState<Row[]>(
      JSON.parse(sessionStorage.getItem("traffic-history") || "[]"),
    );
  async function run() {
    S(true);
    E("");
    try {
      const path = meta.capabilities.historical
        ? "historical"
        : meta.capabilities.historical_reconstructed
          ? "historical-reconstructed"
          : "historical-exploration";
      const r = await Promise.all([api(path, a), api(path, b)]);
      R(r);
      set(
        Object.fromEntries(Object.entries(a).map(([k, v]) => [k, String(v)])),
      );
      const h = [a, ...history].slice(0, 5);
      H(h);
      sessionStorage.setItem("traffic-history", JSON.stringify(h));
    } catch (e: any) {
      E(e.message);
    } finally {
      S(false);
    }
  }
  useEffect(() => {
    run();
  }, []);
  function fields(v: any, update: any, label: string) {
    return (
      <fieldset>
        <legend>{label}</legend>
        <label>州 / 地区</label>
        <select
          value={v.state}
          onChange={(e) => update({ ...v, state: e.target.value })}
        >
          {meta.states.map((s: string) => (
            <option key={s}>{s}</option>
          ))}
        </select>
        <label>历史月份</label>
        <select
          value={v.month}
          onChange={(e) => update({ ...v, month: e.target.value })}
        >
          {meta.months.map((s: string) => (
            <option key={s}>{s}</option>
          ))}
        </select>
        <label>日期类型</label>
        <select
          value={v.day_type}
          onChange={(e) => update({ ...v, day_type: e.target.value })}
        >
          <option value="weekday">工作日</option>
          <option value="weekend">周末</option>
        </select>
        <label>当地四小时时段</label>
        <select
          value={v.hour_start}
          onChange={(e) => update({ ...v, hour_start: +e.target.value })}
        >
          {[0, 4, 8, 12, 16, 20].map((h) => (
            <option value={h} key={h}>
              {String(h).padStart(2, "0")}:00–{String(h + 4).padStart(2, "0")}
              :00
            </option>
          ))}
        </select>
      </fieldset>
    );
  }
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">HISTORICAL SCENARIOS / 03</span>
          <h1>比较历史条件，观察报告差异</h1>
        </div>
        <button onClick={() => download(results)}>
          导出当前结果 <Download size={14} />
        </button>
      </div>
      <div className="notice">
        <Info size={16} />
        {meta.capabilities.historical
          ? "正式历史条件统计"
          : meta.capabilities.historical_reconstructed
            ? "源码重建历史统计：复用仓库原函数，记录间隔按有效 UTC 计算；非原冻结包逐字节恢复。"
            : "最终冻结统计缺失：当前为清洗表重新聚合的历史探索，时长口径单独标注。"}
        当地时间筛选，非单起事故预测。
      </div>
      <div className="historical-layout">
        <aside className="panel controls">
          {fields(a, A, "情景 A")}
          {fields(b, B, "情景 B")}
          <button className="primary" disabled={busy} onClick={run}>
            {busy ? "查询中…" : "比较历史情景"}
            <ArrowRight size={16} />
          </button>
          {history.length > 0 && (
            <>
              <label>最近查询 · 点击恢复 A</label>
              {history.map((h, i) => (
                <button
                  className="history-item"
                  key={i}
                  onClick={() => A(h as any)}
                >
                  {h.state} / {h.month} /{" "}
                  {h.day_type === "weekday" ? "工作日" : "周末"} /{" "}
                  {h.hour_start}:00
                </button>
              ))}
            </>
          )}
        </aside>
        <div className="compare-results">
          {err ? (
            <ErrorBox message={err} retry={run} />
          ) : results ? (
            results.map((r: Row, i: number) => (
              <Result key={i} r={r} title={"情景 " + (i ? "B" : "A")} />
            ))
          ) : (
            <div className="skeleton" />
          )}
        </div>
      </div>
      {results && (
        <div className="notice">
          <Activity size={16} />
          匹配报告差值 B−A：{fmt(results[1].data.n - results[0].data.n)}{" "}
          条。不同收录量不能直接解释为风险差异。
        </div>
      )}
    </>
  );
}
const policies: Record<string, string> = {
  FIFO: "先到先核实",
  LIFO: "后到先核实",
  random_choice: "每次随机选择",
  random_fixed: "固定随机顺序",
  history: "历史比例",
  logistic: "逻辑回归",
  model: "最终模型",
  score_age: "评分与等待时间",
};
function DataTable({ rows }: { rows: Row[] }) {
  if (!rows?.length) return <ErrorBox message="暂无匹配的归档结果" />;
  const keys = Object.keys(rows[0]);
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {keys.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {keys.map((k) => (
                <td key={k}>
                  {r[k] == null ? "—" : typeof r[k] === "number"
                    ? fmt(r[k], 4)
                    : typeof r[k] === "object"
                      ? JSON.stringify(r[k])
                      : String(r[k] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Replication({ kind }: {kind: "ranking" | "queue" | "research"}) {
  const [params,setParams]=useSearchParams();
  const period=params.get("period")||"2023Q1", budget=Number(params.get("budget")||".1"),
    state=params.get("state")||"ALL", service=Number(params.get("service")||15),
    staff=Number(params.get("staff")||1), deadline=Number(params.get("deadline")||30);
  const change=(values:Row)=>{const next=new URLSearchParams(params);Object.entries(values).forEach(([k,v])=>next.set(k,String(v)));setParams(next);};
  const {data:info}=useData("replication/metadata");
  const {data:ev}=useData("replication/evaluation");
  const {data:catalog}=useData("replication/catalog");
  const [result,R]=useState<Row|null>(null),[error,E]=useState(""),
    [id,I]=useState(""),[score,S]=useState<any>(null),[truth,O]=useState<any>(null);
  useEffect(()=>{if(catalog?.length&&!id)I(String(catalog[0].id));},[catalog]);
  useEffect(()=>{
    if(kind==="research")return;
    let active=true;
    E(""); R(null);
    api("replication/"+kind,kind==="ranking"?{period,budget,state}:{period,service_minutes:service,reviewers:staff,deadline_minutes:deadline})
      .then(r=>{if(active)R(r);}).catch(e=>{if(active)E(e.message);});
    return ()=>{active=false;};
  },[kind,period,budget,state,service,staff,deadline]);
  const names:Row={model:"重训候选",logistic:"逻辑回归",history:"历史时空比例",random_expected:"随机期望",...policies};
  names.model="重训候选";
  const rows=result?.rows||[], four=kind==="queue"?rows.filter((r:Row)=>r.grade===4):rows;
  const selectedPolicy=params.get("policy")||"FIFO";
  const best=four.find((r:Row)=>r.policy===(kind==="queue"?selectedPolicy:"model"));
  const bar=(data:Row[],field:string)=>({tooltip:{trigger:"axis"},grid:{left:65,right:20,bottom:85},
    xAxis:{type:"category",data:data.map(r=>names[r.policy]),...axis,axisLabel:{color:"#a5b4ca",rotate:25}},
    yAxis:{type:"value",...axis},series:[{type:"bar",data:data.map(r=>({value:r[field],itemStyle:{color:r.policy==="model"?"#38bdf8":"#446580"}})),barMaxWidth:42}]});
  async function runReplay(observed=false) {
    try {E("");const data=await api("replication/"+(observed?"observed":"replay"),{ids:[Number(id)]});observed?O(data):S(data);}
    catch(e:any){E(e.message);}
  }
  const selectId=(value:string)=>{I(value);S(null);O(null);};
  return <>
    <div className="page-heading"><div><span className="eyebrow">INDEPENDENT REPLICATION / V1</span>
      <h1>{kind==="ranking"?"重训模型的固定预算历史排序":kind==="queue"?"比较八种历史核实策略":"等级模型复现实验与案例验证"}</h1></div>
      <button onClick={()=>download(kind==="research"?ev:result)}>导出实验结果 <Download size={14}/></button></div>
    <div className="notice"><Info size={16}/>独立复现实验 v1 · Source1 的二级及四级报告 · 开发期锁定候选后确认 · 原最终验收等级不继承。测试历史曾被研究使用。</div>
    {kind!=="research"?<>
      <div className="archive-layout"><aside className="panel controls">
        <label>历史确认周期</label><select value={period} onChange={e=>change({period:e.target.value})}><option>2022Q4</option><option>2023Q1</option></select>
        {kind==="ranking"?<>
          <label>支持地区</label><select value={state} onChange={e=>change({state:e.target.value})}>{(info?.states||["ALL"]).map((s:string)=><option key={s}>{s}</option>)}</select>
          <label>核实预算 <b>{pct(budget)}</b></label><input type="range" aria-label="核实预算" min="0" max="7" step="1"
            value={[.01,.02,.05,.1,.15,.2,.3,.5].indexOf(budget)} onChange={e=>change({budget:[.01,.02,.05,.1,.15,.2,.3,.5][+e.target.value]})}/>
          <div className="budget-ticks">{[1,2,5,10,15,20,30,50].map(v=><span key={v}>{v}%</span>)}</div>
          <p>当前使用同一全量确认队列。原逻辑回归共同样本索引缺失，未开放共同队列。</p>
          <p className="note">州级每期至少2000条报告、30条四级报告。随机发现量是数学期望。</p>
        </>:<>
          <label>单次核实 / 分钟</label><select value={service} onChange={e=>change({service:+e.target.value,deadline:[15,30,60].find(d=>d>=Math.max(+e.target.value,deadline))})}>{[5,10,15,20,30].map(v=><option key={v}>{v}</option>)}</select>
          <label>每县核实人员 / 人</label><select value={staff} onChange={e=>change({staff:+e.target.value})}>{[1,2,3].map(v=><option key={v}>{v}</option>)}</select>
          <label>到达到完成时限 / 分钟</label><select value={deadline} onChange={e=>change({deadline:+e.target.value})}>{[15,30,60].map(v=><option key={v} disabled={v<service}>{v}</option>)}</select>
          <label>查看策略 · 默认 FIFO</label><select value={selectedPolicy} onChange={e=>change({policy:e.target.value})}>{Object.entries(policies).map(([k,v])=><option value={k} key={k}>{k} · {k==="model"?"重训候选":v}</option>)}</select>
          <p>八策略使用相同到达记录及资源配置。9月预热后跨季度连续运行，每县独立服务，不中断正在核实的报告。</p>
          <p className="note">随机策略各重复100次。标准误反映模拟随机误差。等待指标采用到达到完成的总间隔。</p>
        </>}
      </aside><section>{error?<ErrorBox message={error}/>:best?<>
        <div className="stats"><div><label>{kind==="ranking"?"队列报告":"四级报告"}</label><strong>{fmt(best.records??best.n)}</strong></div>
          <div><label>{kind==="ranking"?"实际发现四级报告":"及时发现四级报告"}</label><strong>{fmt(best.hits??best.timely)}</strong></div>
          <div><label>四级报告覆盖率</label><strong>{pct(best.coverage)}</strong></div></div>
        {kind==="ranking"?<><div className="notice">核实前 {pct(budget)} 的报告，可覆盖 {pct(best.coverage)} 的四级报告，相比历史比例多发现 {fmt(best.extra_vs_history)} 条。确认期结果如实保留，增量可能为负。</div>
          <Chart title="预算与四级报告覆盖率" subtitle="相同历史样本；纵轴为覆盖率" height={310} option={{tooltip:{trigger:"axis"},legend:{textStyle:{color:"#a5b4ca"}},xAxis:{type:"category",data:[1,2,5,10,15,20,30,50].map(v=>v+"%"),...axis},yAxis:{type:"value",max:1,...axis},
            series:["model","logistic","history","random_expected"].map(p=>({name:names[p],type:"line",smooth:false,data:result!.curves.filter((r:Row)=>r.policy===p).map((r:Row)=>r.coverage)}))}}/>
          <div className="chart-grid two"><Chart title="当前预算发现量 / 条" height={310} option={bar(four,"hits")}/><Chart title="相对历史比例新增发现 / 条" height={310} option={bar(four,"extra_vs_history")}/></div>
          <DataTable rows={four.map((r:Row)=>({"策略":names[r.policy],"核实数量":r.reviewed,"发现数量":r.hits,"覆盖率":pct(r.coverage),"命中率":pct(r.precision),"Lift":r.lift}))}/>
        </>:<>
          <Chart title="八策略及时发现四级报告 / 条" subtitle="随机策略展示100次重复均值" height={320} option={bar(four,"timely")}/>
          <Chart title="及时覆盖率与平均完成间隔" subtitle="横轴分钟，纵轴四级报告及时覆盖率" height={290} option={{tooltip:{formatter:(p:any)=>p.data[2]+" · "+fmt(p.data[0],1)+"分钟 · "+pct(p.data[1])},xAxis:{type:"value",...axis},yAxis:{type:"value",max:1,...axis},series:[{type:"scatter",symbolSize:15,data:four.map((r:Row)=>[r.wait_mean,r.coverage,names[r.policy]])}]}}/>
          <DataTable rows={rows.map((r:Row)=>({"策略":names[r.policy],"等级":r.grade||"全部","样本量":r.n,"及时发现":r.timely,"覆盖率":pct(r.coverage),"平均完成间隔/分钟":r.wait_mean,"P95/分钟":r.wait_p95,"随机标准误":r.se}))}/>
        </>}
      </>:<div className="skeleton"/>}</section></div>
    </>:ev?<>
      <div className="notice">开发期选中 {ev.selection.winner}；三个开发季度平均Top10覆盖率与AP已在确认前锁定。四级判别阈值 {fmt(ev.experiment.rule.threshold,4)} 来自选择期。当前仅恢复等级排序任务，其余时长研究继续使用现存实验。</div>
      <DataTable rows={Object.entries(ev.experiment.periods).map(([p,m]:[string,any])=>({"季度":p,"样本量":m.model.n,"AP":m.model.ap,"Macro-F1":m.model.macro_f1,"Top10覆盖率":pct(m.model.top10.coverage),"历史比例Top10":pct(m.historical.top10.coverage),"逻辑回归Top10":pct(ev.baseline.periods[p].model.top10.coverage)}))}/>
      <div className="chart-grid two">{Object.entries(ev.experiment.periods).map(([p,m]:[string,any])=><Chart key={p} title={p+" 真实混淆矩阵"} subtitle="横轴预测，纵轴真实；阈值来自选择期" height={280} option={{tooltip:{},xAxis:{type:"category",data:["二级","四级"],...axis},yAxis:{type:"category",data:["二级","四级"],...axis},visualMap:{min:0,max:Math.max(...m.model.confusion.flat()),show:false,inRange:{color:["#152b43","#38bdf8"]}},series:[{type:"heatmap",label:{show:true},data:m.model.confusion.flatMap((row:number[],y:number)=>row.map((v:number,x:number)=>[x,y,v]))}]}}/>)}</div>
      <div className="panel replay"><h2>真实历史案例验证</h2><div className="research-toolbar">
        <button disabled={!catalog?.length} onClick={()=>{const i=catalog.findIndex((c:Row)=>String(c.id)===id);selectId(String(catalog[(i-1+catalog.length)%catalog.length].id));}}>上一条</button>
        <select aria-label="独立实验案例" value={id} onChange={e=>selectId(e.target.value)}>{catalog?.map((c:Row)=><option key={c.id}>{c.id}</option>)}</select>
        <button disabled={!catalog?.length} onClick={()=>{const i=catalog.findIndex((c:Row)=>String(c.id)===id);selectId(String(catalog[(i+1)%catalog.length].id));}}>下一条</button>
        <button className="primary" disabled={!id} onClick={()=>runReplay()}>运行重训模型评分</button></div>
        <div className="boundary-grid"><div><h3>允许展示的输入</h3><pre>{JSON.stringify(catalog?.find((c:Row)=>String(c.id)===id)?.display,null,2)}</pre></div><div><h3>模型实时推理结果</h3><pre>{score?JSON.stringify(score,null,2):"选择历史案例并运行模型"}</pre></div></div>
        <button disabled={!score} onClick={()=>runReplay(true)}>查看历史真实结果</button>{truth&&<pre>{JSON.stringify(truth,null,2)}</pre>}
        {error&&<ErrorBox message={error}/>}
        <p className="note">案例库按正确与错误案例分层选取，用于理解误差，不能据此估计整体准确率。模型评分与真实标签分别请求。</p>
      </div>
    </>:<div className="skeleton"/>}
    <div className="notice">独立历史复算 · 不具备实际调度能力。等级评分与空间分析的三级及四级占比采用不同目标。</div>
  </>;
}
function Archive({ kind, meta }: { kind: "ranking" | "queue"; meta: Row }) {
  if(meta.capabilities.replication)return <Replication kind={kind}/>;
  return <OriginalArchive kind={kind} meta={meta}/>;
}
function OriginalArchive({ kind, meta }: { kind: "ranking" | "queue"; meta: Row }) {
  const isRank = kind === "ranking",
    available = meta.capabilities[kind];
  const [p, P] = useState("2023Q1"),
    [cohort, C] = useState("full"),
    [budget, B] = useState(3),
    [service, S] = useState(15),
    [staff, F] = useState(1),
    [deadline, D] = useState(30),
    [policy, Y] = useState("FIFO"),
    [rows, R] = useState<Row[] | null>(null),
    [err, E] = useState("");
  const budgets = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5];
  useEffect(() => {
    if (!available) return;
    let active = true;
    const body = isRank
      ? { period: p, cohort, state: "ALL", budget: budgets[budget] }
      : {
          period: p,
          service_minutes: service,
          reviewers: staff,
          deadline_minutes: deadline,
          policy,
        };
    api(kind, body)
      .then((r) => active && R(r.data))
      .catch((e) => active && E(e.message));
    return () => {
      active = false;
    };
  }, [p, cohort, budget, service, staff, deadline, policy, available]);
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">
            {isRank ? "FIXED-BUDGET RANKING / 04" : "VERIFICATION QUEUE / 05"}
          </span>
          <h1>
            {isRank
              ? "有限核实预算，能发现多少四级报告？"
              : "核实效率与等待代价之间"}
          </h1>
        </div>
        <span className="badge amber">
          {available ? "历史归档应用" : "冻结结果未恢复"}
        </span>
      </div>
      <div className="archive-layout">
        <section className="panel controls">
          <h3>{isRank ? "核实预算设置" : "队列机制参数"}</h3>
          <label>历史测试周期</label>
          <select value={p} onChange={(e) => P(e.target.value)}>
            <option>2022Q4</option>
            <option>2023Q1</option>
          </select>
          {isRank ? (
            <>
              <label>样本队列</label>
              <select value={cohort} onChange={(e) => C(e.target.value)}>
                <option value="full">全量队列 / full</option>
                <option value="common">共同样本 / common</option>
              </select>
              <label>
                核实预算 <b>{pct(budgets[budget])}</b>
              </label>
              <input
                type="range"
                aria-label="核实预算"
                min="0"
                max="7"
                step="1"
                value={budget}
                onChange={(e) => B(+e.target.value)}
              />
              <div className="budget-ticks">
                {budgets.map((b) => (
                  <span key={b}>{b * 100}</span>
                ))}
              </div>
              <p className="note">
                仅支持已验证的 8
                个预算档位；随机策略为期望发现量。州级支持范围须由最终白名单确认。
              </p>
            </>
          ) : (
            <>
              <label>单次核实耗时 / 分钟</label>
              <select
                value={service}
                onChange={(e) => {
                  S(+e.target.value);
                  if (+e.target.value > deadline) D(30);
                }}
              >
                {[5, 10, 15, 20, 30].map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
              <label>核实人员 / 人</label>
              <select value={staff} onChange={(e) => F(+e.target.value)}>
                {[1, 2, 3].map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
              <label>到达至完成时限 / 分钟</label>
              <select value={deadline} onChange={(e) => D(+e.target.value)}>
                {[15, 30, 60].map((x) => (
                  <option disabled={x < service} key={x}>
                    {x}
                  </option>
                ))}
              </select>
              <label>队列策略</label>
              <select value={policy} onChange={(e) => Y(e.target.value)}>
                {Object.entries(policies).map(([k, v]) => (
                  <option value={k} key={k}>
                    {k} · {v}
                  </option>
                ))}
              </select>
            </>
          )}
          <button onClick={() => download(rows)} disabled={!rows}>
            <Download size={14} />
            导出归档结果
          </button>
        </section>
        <section className="panel archive-main">
          {!available ? (
            <>
              <div className="archive-icon">
                {isRank ? <Activity size={38} /> : <Layers size={38} />}
              </div>
              <span className="eyebrow">AWAITING VERIFIED ARCHIVE</span>
              <h2>{isRank ? "排序结果尚未恢复" : "队列预计算结果尚未恢复"}</h2>
              <p>
                现有目录只有运行时源码，缺少
                {isRank
                  ? " ranking_full.json、地区白名单与模型验收表"
                  : " simulation/outcomes.json 与重复模拟统计"}
                。<br />
                参数控件保留契约范围；恢复完整交付包后由原始 runtime.request
                调用。
              </p>
              <div className="boundary-grid">
                <div>
                  <b>{isRank ? "目标：四级报告" : "默认：FIFO"}</b>
                  <span>
                    {isRank
                      ? "与空间分析的三级及四级口径区分"
                      : "不会默认模型策略最优"}
                  </span>
                </div>
                <div>
                  <b>仅限历史研究</b>
                  <span>
                    {isRank
                      ? "不开放自由输入实时预测"
                      : "不具备真实人员调度能力"}
                  </span>
                </div>
              </div>
            </>
          ) : err ? (
            <ErrorBox message={err} />
          ) : rows ? (
            <DataTable rows={rows} />
          ) : (
            <div className="skeleton" />
          )}
        </section>
      </div>
      <div className="notice">
        <Info size={16} />
        {isRank
          ? "固定预算排序仅适用于归档样本，不能视为实时事故判定。"
          : "历史交通报告核实机制模拟；模型增量尚未充分证明，及时发现数量与等待公平性可能存在权衡。"}
      </div>
    </>
  );
}
function Research({ meta }: { meta: Row }) {
  const [params, set] = useSearchParams();
  const tab = params.get("tab") || "模型总览";
  const { data: e, error } = useData("evaluation");
  const { data: registry } = useData("models");
  const [period, P] = useState("test"),
    [task, T] = useState("severity_ranking"),
    [catalog, C] = useState<Row[]>([]),
    [id, I] = useState(""),
    [score, S] = useState<any>(null),
    [truth, O] = useState<any>(null),
    [err, E] = useState("");
  useEffect(() => {
    if (tab !== "历史案例回放" || !meta.capabilities.replay) return;
    api("catalog?task=" + task)
      .then((r) => {
        C(r);
        I(String(r[0]?.id || ""));
      })
      .catch((e) => E(e.message));
    S(null);
    O(null);
  }, [task, tab]);
  const m = e
    ? period === "test"
      ? e.test.selected
      : e.test_years.find((r: Row) => String(r.year) === period)
    : null;
  async function replay(observed = false) {
    try {
      const ids = id.split(",").map((s) => Number(s.trim()));
      if (
        ids.length > 100 ||
        ids.some(
          (x) => !Number.isInteger(x) || !catalog.some((c) => c.id === x),
        )
      )
        throw Error("仅允许目录内的 1–100 个整数 ID");
      const r = await api(observed ? "observed" : "replay", { task, ids });
      observed ? O(r.data) : (S(r.data), O(null));
      E("");
    } catch (e: any) {
      E(e.message);
    }
  }
  return (
    <>
      <div className="page-heading">
        <div>
          <span className="eyebrow">MODEL RESEARCH / 06</span>
          <h1>让模型能力，经得起验证</h1>
        </div>
        <span className="badge">历史研究 · 不开放自由输入预测</span>
      </div>
      <div className="section-tabs">
        {["模型总览", "等级模型", "时长模型", "历史案例回放"].map((t) => (
          <button
            className={tab === t ? "active" : ""}
            key={t}
            onClick={() => set({ tab: t })}
          >
            {t}
          </button>
        ))}
      </div>
      {meta.capabilities.replication && (tab === "等级模型" || tab === "历史案例回放") ? <Replication kind="research"/> : tab === "模型总览" ? (
        <>
          <div className="research-hero panel">
            <span className="eyebrow">EVIDENCE BEFORE CLAIMS</span>
            <h2>研究结果的价值，也包括它的边界。</h2>
            <p>
              按最终验收与实际资产决定开放范围。当前未找到最终模型验收矩阵，不能推定任何模型已获业务部署批准。
            </p>
          </div>
          <div className="chart-grid">
            <div className="panel research-card">
              <span className="badge">已有实验评价 · 非最终验收</span>
              <h2>记录起止间隔三分类</h2>
              <p>CatBoost · 短 ≤60、中 (60,120]、长 (120,1440] 分钟</p>
              <strong>{e ? e.test.selected.macro_F1.toFixed(4) : "—"}</strong>
              <span>历史测试 Macro-F1</span>
              <p>
                来自
                best_duration_model/evaluation/selected_metrics.json。与最终
                duration_research 冻结包可能使用不同口径。
              </p>
              <button onClick={() => set({ tab: "时长模型" })}>
                阅读实验结果
                <ArrowUpRight size={15} />
              </button>
            </div>
            <div className="panel research-card">
              <span className="badge amber">待恢复验收证据</span>
              <h2>最终登记与平台开放范围</h2>
              <p>{registry?.message || "模型登记已加载"}</p>
              <p>
                B 级历史应用、C 级研究回放、D
                级禁止开放等状态，需要最终验收矩阵支持；不能凭早期规划认定。
              </p>
              {registry?.available !== false && registry?.models && (
                <pre>{JSON.stringify(registry.models, null, 2)}</pre>
              )}
            </div>
          </div>
        </>
      ) : tab === "时长模型" ? (
        error ? (
          <ErrorBox message={error} />
        ) : m ? (
          <>
            <div className="research-toolbar">
              <p>已有独立时长实验 · 不冒充最终冻结模型</p>
              <select value={period} onChange={(e) => P(e.target.value)}>
                <option value="test">2022–2023 历史测试</option>
                <option value="2022">2022</option>
                <option value="2023">2023</option>
              </select>
            </div>
            <div className="stats">
              <div>
                <label>Macro-F1</label>
                <strong>{m.macro_F1.toFixed(4)}</strong>
              </div>
              <div>
                <label>准确率</label>
                <strong>{pct(m.accuracy)}</strong>
              </div>
              <div>
                <label>均衡准确率</label>
                <strong>{pct(m.balanced_accuracy)}</strong>
              </div>
              <div>
                <label>有效样本</label>
                <strong>
                  {fmt(m.support.reduce((a: number, b: number) => a + b, 0))}
                </strong>
              </div>
            </div>
            <div className="chart-grid two">
              <Chart
                title="真实混淆矩阵"
                subtitle="行：历史真实类别 · 列：模型输出"
                height={310}
                option={{
                  tooltip: {
                    formatter: (p: any) =>
                      `真实 ${["短", "中", "长"][p.value[1]]} / 输出 ${["短", "中", "长"][p.value[0]]}<br/>${fmt(p.value[2])} 条`,
                  },
                  xAxis: {
                    type: "category",
                    data: ["短", "中", "长"],
                    ...axis,
                  },
                  yAxis: {
                    type: "category",
                    data: ["短", "中", "长"],
                    ...axis,
                  },
                  visualMap: {
                    show: false,
                    min: 0,
                    max: Math.max(...m.confusion_matrix.flat()),
                    inRange: { color: ["#152b40", "#236684", "#51d2d3"] },
                  },
                  series: [
                    {
                      type: "heatmap",
                      label: {
                        show: true,
                        color: "#fff",
                        formatter: (p: any) => fmt(p.value[2]),
                      },
                      data: m.confusion_matrix.flatMap(
                        (r: number[], i: number) => r.map((v, j) => [j, i, v]),
                      ),
                    },
                  ],
                }}
              />
              <Chart
                title="各类别精确率与召回率"
                subtitle="探索性历史回测，跨期表现存在变化"
                height={310}
                option={{
                  legend: { textStyle: { color: "#a5b4ca" } },
                  xAxis: {
                    type: "category",
                    data: ["短", "中", "长"],
                    ...axis,
                  },
                  yAxis: { type: "value", max: 1, ...axis },
                  series: [
                    {
                      name: "Precision",
                      type: "bar",
                      data: m.precision,
                      barMaxWidth: 28,
                    },
                    {
                      name: "Recall",
                      type: "bar",
                      data: m.recall,
                      barMaxWidth: 28,
                    },
                  ],
                }}
              />
            </div>
            <div className="notice">
              <Info size={16} />
              决策使用验证期确定的类别权重；调整得分不是校准概率。记录起止间隔不等于道路恢复时间，测试历史曾反复查看。
            </div>
          </>
        ) : (
          <div className="skeleton" />
        )
      ) : tab === "等级模型" ? (
        <div className="panel research-hero">
          <span className="badge amber">最终评价数据缺失</span>
          <h2>区分三个研究问题</h2>
          <div className="boundary-grid">
            <div>
              <b>历史等级分布</b>
              <span>描述性统计；空间高影响口径为三级及四级</span>
            </div>
            <div>
              <b>固定预算排序</b>
              <span>目标为四级报告；只在归档队列研究</span>
            </div>
            <div>
              <b>单起事故自由预测</b>
              <span>未获最终验收支持，不开放</span>
            </div>
          </div>
          <p>
            当前没有最终等级模型混淆矩阵、AP
            或特征贡献资产，因此不展示推测结果。
          </p>
        </div>
      ) : (
        <div className="panel replay">
          <div className="research-toolbar">
            <select
              value={task}
              onChange={(e) => {
                T(e.target.value);
                S(null);
                O(null);
              }}
            >
              <option value="severity_ranking">
                severity_ranking / 等级评分
              </option>
              <option value="duration_research">
                duration_research / 时长三分类
              </option>
              <option value="duration_binary">
                duration_binary / 长时二分类
              </option>
            </select>
            <select
              aria-label="历史案例"
              value={id}
              disabled={!catalog.length}
              onChange={(e) => {
                I(e.target.value);
                S(null);
                O(null);
              }}
            >
              {catalog.length ? (
                catalog.map((c) => <option key={c.id}>{c.id}</option>)
              ) : (
                <option>真实目录未恢复</option>
              )}
            </select>
            <button
              className="primary"
              disabled={!catalog.length}
              onClick={() => replay()}
            >
              运行历史评分 <Play size={14} />
            </button>
          </div>
          {err && <ErrorBox message={err} />}
          <div className="boundary-grid">
            <div>
              <span className="eyebrow">KNOWN INPUTS</span>
              <pre>
                {catalog.length
                  ? JSON.stringify(
                      catalog.find((c) => String(c.id) === id)?.display,
                      null,
                      2,
                    )
                  : "缺少真实案例目录，无法展示已知输入。"}
              </pre>
            </div>
            <div>
              <span className="eyebrow">MODEL REPLAY</span>
              <pre>
                {score
                  ? JSON.stringify(score, null, 2)
                  : "评分仅接受历史 ID，不接受修改特征或标签。"}
              </pre>
            </div>
          </div>
          <button disabled={!score} onClick={() => replay(true)}>
            查看历史真实结果
          </button>
          {truth && <pre>{JSON.stringify(truth, null, 2)}</pre>}
          <p className="note">
            replay 与 observed 分别调用；真实结果在用户揭示后才加载。每批最多
            100 个目录内合法整数 ID。
          </p>
        </div>
      )}
    </>
  );
}
const routes = [
  ["overview", "数据总览"],
  ["explorer", "时空探索"],
  ["historical", "历史查询"],
  ["ranking", "智能排序"],
  ["simulation", "管理模拟"],
  ["predict", "情景预测"],
  ["research", "模型研究"],
];
function App() {
  const { data: o, error, retry } = useData("overview"),
    { data: meta, error: metaError } = useData("metadata");
  const location = useLocation(),
    nav = useNavigate();
  const [help, H] = useState(false),
    [present, P] = useState(false);
  const page = location.pathname.split("/")[1] || "overview";
  useEffect(() => {
    if (location.pathname === "/") nav("/overview", { replace: true });
  }, []);
  useEffect(() => {
    document.title =
      (routes.find((r) => r[0] === page)?.[1] || "数据总览") +
      " · US Traffic Analytics";
    window.scrollTo(0, 0);
  }, [page]);
  return (
    <div className={present ? "app presenting" : "app"}>
      <header className="topbar">
        <NavLink className="brand" to="/overview">
          <span className="brand-icon">
            <Activity size={23} />
          </span>
          <span>
            TRAFFIC<span className="brand-light"> / ATLAS</span>
            <small>US ACCIDENT ANALYTICS</small>
          </span>
        </NavLink>
        <nav>
          {routes.map(([path, name]) => (
            <NavLink key={path} to={"/" + path}>
              {name}
            </NavLink>
          ))}
        </nav>
        <div className="top-actions">
          <span className="local">
            <span className="dot" />
            离线数据工作台
          </span>
          <button
            className="icon ghost"
            title="数据来源与指标说明"
            onClick={() => H(true)}
          >
            <Info size={17} />
          </button>
          <button
            className="icon ghost"
            title="全屏课堂演示"
            onClick={async () => {
              try {
                if (!document.fullscreenElement) {
                  await document.documentElement.requestFullscreen();
                  P(true);
                } else {
                  await document.exitFullscreen();
                  P(false);
                }
              } catch {
                P(!present);
              }
            }}
          >
            <Maximize2 size={17} />
          </button>
        </div>
      </header>
      <main>
        <div className="breadcrumb">
          <Globe2 size={13} />
          研究工作台 <ChevronRight size={12} />
          <span>{routes.find((r) => r[0] === page)?.[1]}</span>
          <button
            onClick={() => {
              nav("/" + page);
              window.location.reload();
            }}
          >
            <RotateCcw size={12} />
            重置当前页面
          </button>
        </div>
        {error || metaError ? (
          <ErrorBox
            message={"数据服务不可用：" + (error || metaError)}
            retry={retry}
          />
        ) : !o || !meta ? (
          <div className="loading">
            <div className="skeleton" />
            <p>正在加载真实聚合统计…</p>
          </div>
        ) : page === "predict" ? (
          <Scenario />
        ) : page === "overview" ? (
          <Overview o={o} />
        ) : page === "explorer" ? (
          <Explorer o={o} meta={meta} />
        ) : page === "historical" ? (
          <Historical meta={meta} />
        ) : page === "ranking" ? (
          <Archive key="ranking" kind="ranking" meta={meta} />
        ) : page === "simulation" ? (
          <Archive key="queue" kind="queue" meta={meta} />
        ) : page === "research" ? (
          <Research meta={meta} />
        ) : (
          <ErrorBox message="页面不存在" />
        )}
        <footer>
          <span>
            US-Accidents · 历史报告研究 / {meta ? fmt(meta.rows) : "—"}{" "}
            条清洗记录
          </span>
          <span>
            报告量 ≠ 发生概率 <i>·</i> 记录间隔 ≠ 恢复时间{" "}
            <button onClick={() => H(true)}>
              数据与口径 <ArrowUpRight size={12} />
            </button>
          </span>
        </footer>
      </main>
      {help && (
        <div className="modal-backdrop" onClick={() => H(false)}>
          <section
            className="modal panel"
            role="dialog"
            aria-modal="true"
            aria-label="数据说明"
            onClick={(e) => e.stopPropagation()}
          >
            <header>
              <h2>数据来源与研究边界</h2>
              <button
                className="icon"
                onClick={() => H(false)}
                aria-label="关闭说明"
              >
                <X size={20} />
              </button>
            </header>
            <p>
              US-Accidents 全量清洗表
              03_Cleaned_Data.csv，经独立脚本聚合。等级复现实验采用独立训练版本，时长情景预测复用既有CatBoost权重，原研究资产保留。
            </p>
            <p>
              州界来自美国人口普查局 2023 Cartographic Boundary。20 km / 5 km
              格网在 EPSG:5070 聚合后转换为 WGS84 展示。局部 5 km
              仅覆盖四个明确窗口。
            </p>
            <p>
              空间高影响占比采用等级 3、4；固定预算排序目标为等级
              4。记录间隔来自清洗后的
              duration_min（0&lt;T≤1440），不会表示为实际恢复时间。
            </p>
            <p>
              采集覆盖与来源机制存在差异；气象统计只表示关联，不能解释为因果。最终冻结包缺失时，相应模型功能不开放。
            </p>
            <button
              onClick={() => meta && download(meta, "data-provenance.json")}
            >
              <Download size={15} />
              导出来源、指纹与计算口径
            </button>
          </section>
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
