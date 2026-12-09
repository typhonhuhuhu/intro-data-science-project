"""Saved-output reports grouped by research stage."""
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent


def stage234():
    """Rebuild the stage234 report from saved experiment outputs."""
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    BASE = ROOT_DIRECTORY / "Analysis/severity_stage234"
    
    results = pd.read_csv(BASE / "results.csv")
    assert len(results) == 5, "The fixed first round has not finished"
    assert results.convergence_warning.isna().all(), "Resolve convergence warnings before summarizing"
    audit = json.loads((BASE / "audit.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(BASE / "split_labels.csv")
    per_class = []
    for row in results.itertuples():
        table = pd.read_csv(BASE / f"{row.model}_{row.n_train}_classification.csv", index_col=0)
        for label in ["1", "2", "3", "4"]:
            item = table.loc[label].to_dict()
            item.update(model=row.model, n_train=row.n_train, label=label)
            per_class.append(item)
    pd.DataFrame(per_class).to_csv(BASE / "per_class_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, group in results.loc[results.model.ne("majority")].groupby("model"):
        ax.plot(group.n_train, group.macro_f1, marker="o", label=name)
    ax.axhline(results.iloc[0].macro_f1, linestyle="--", color="gray", label="majority")
    ax.set(xlabel="Training sample size", ylabel="Validation Macro-F1 (fixed 4 classes)",
           title="Preliminary learning curves: fixed settings, one seed")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(BASE / "learning_curve.png", dpi=160)
    lines = [
        "工作②③④完成报告",
        "",
        "② 数据核验",
        f"清洗表 {audit['clean_rows']:,} 行；等级表 {audit['severity_rows']:,} 行；保留率 {audit['retention_pct']:.4f}%。",
        "已逐行核对还原样本与等级任务表的开始时间、坐标、等级和split；验证通过。文件SHA256已保存。",
        "事故ID哈希与开始时间/精确坐标事件代理均未发现重复；未做模糊时空实体匹配，因此不能排除近似重复上报。",
        "各等级保留率47.05%-48.59%，各来源46.60%-47.94%；地区保留率存在差异：MD约39.38%，NM约50.22%。",
        "训练/验证/测试分布：", labels.to_string(index=False),
        f"基础清洗表跨边界记录 {audit['cross_boundary_base_rows']} 条，最终保留 {audit['cross_boundary_retained_rows']} 条。遵循既定归train规则。",
        "等级1在验证集只有66条；2023年只出现2/4级；来源之间等级构成差异大，不能直接将其归因于标签定义变化。",
        "原始重复删除数541612来自既有清洗统计缓存，本轮没有重新执行原始CSV清洗。",
        "追溯信息见trace.csv.gz，包含task_row、事故ID、基础表行号、来源、年份、等级和split。",
        "",
        "③ 冻结协议",
        "protocol.json在首个模型训练前保存，记录数据/代码校验值、依赖版本、固定种子、样本规模和算法参数。",
        "F-B：时间＋经纬度/行政区/邮编＋昼夜＋天气及缺失标记；首轮不含道路设施和街道。",
        "嵌套按年份×等级等比例抽样：50000、200002条（整数分配使第二档比目标多2条）。",
        "完整验证集669802条；不搜索参数，不早停，不计算测试预测分数。",
        "首轮复用现有训练集拟合的天气填补值；编码词表/低频处理/缩放只在各自训练子集拟合。",
        "因此学习曲线是共享天气准备条件下的初筛，不能声称是从原始数据开始的严格内部时间验证。",
        "",
        "④ 实验结果",
        results[["model", "n_train", "macro_f1", "accuracy", "log_loss", "fit_seconds", "model_MB"]].round(5).to_string(index=False),
        "",
        "逐类结果见per_class_comparison.csv、各模型classification/confusion/monthly文件；验证预测均已保存。",
        "所有模型输出概率和为1，类别顺序核验为1/2/3/4，保存重载后的前20条预测与原结果一致。逻辑回归两档均无收敛告警。",
        "模型joblib包含分类器、拟合编码器和特征元信息；依赖severity_stage234.frame_base构造输入，天气填补仍在上游。",
        "这些是研究候选，尚不是包含原始请求填补和地理服务的完整平台部署包。",
        "训练时间含该模型编码拟合及训练，不含CSV读取、审计、评估和文件压缩。模型MB为压缩joblib体积。",
        "预测时间是完整验证批次，不能当作API单请求延迟。内存字段是评估时进程RSS快照，不是峰值或模型独占内存。",
        "",
        "比较边界",
        "本轮单随机种子、固定模型复杂度、两档样本规模，仅用于决定后续候选。未比较权重、设施、街道、CatBoost、全量训练或概率校准。",
        "分类指标改进不代表概率质量同步改进。验证少数类和来源/年份差异需要后续时间验证与误差分析。",
        "⑤⑥⑦的具体实施与比较方法见next_steps_567.txt；本轮没有自动启动这些后续实验。",
        "",
        "复现：在项目根目录运行 python -c \"import severity_stage234 as s; s.main()\"，再运行 python -m severity_reports stage234。",
        "复现会覆盖本目录中的同名实验输出；既有数据CSV与原有预处理脚本不修改。",
    ]
    (BASE / "report_234.txt").write_text("\n".join(lines), encoding="utf-8")
    print(results.round(5).to_string(index=False))


def class1():
    """Rebuild the class1 report from saved experiment outputs."""
    import json
    import hashlib
    import warnings
    from pathlib import Path
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np
    import pandas as pd
    ROOT = ROOT_DIRECTORY
    OUT = ROOT / "Analysis/severity_class1"
    
    results = pd.read_csv(OUT / "results.csv")
    assert len(results) == 4
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    details = json.loads((OUT / "class1_error_summary.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT / "severity_class1.py").read_bytes()).hexdigest() == protocol["code_sha256"]
    checks = []
    for name in results.version:
        bundle = joblib.load(OUT / f"{name}.joblib")
        raw_cases = pd.read_csv(OUT / f"{name}_class1_cases.csv.gz", dtype={"zipcode": "string"}, nrows=20)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            got = bundle["inputs"].predict_proba(bundle["model"], raw_cases, bundle["family"])
        np.testing.assert_allclose(got, raw_cases[["p1", "p2", "p3", "p4"]].to_numpy(), rtol=1e-10, atol=1e-12)
        checks.append(name)
    (OUT / "verification.json").write_text(json.dumps({"frozen_code_hash_matches": True,
        "raw_case_to_reloaded_pipeline_probability_matches": checks, "rows_per_model": 20}, indent=2), encoding="utf-8")
    assert (results.class1_true_positive + results.class1_false_negative).eq(66).all()
    prior_train = protocol["train_class_counts"]["1"] / protocol["sizes"]["train"]
    prior_val = 66 / protocol["sizes"]["val"]
    if not (OUT / "class1_source_year_profile.csv").exists():
        parts = []
        for chunk in pd.read_csv(ROOT / "Analysis/severity_stage234/trace.csv.gz",
                usecols=["split", "source", "year", "severity"], chunksize=200_000):
            parts.append(chunk.loc[chunk.severity.eq(1) & chunk.split.ne("test")].groupby(
                ["split", "year", "source"]).size().rename("n").reset_index())
        pd.concat(parts).groupby(["split", "year", "source"])["n"].sum().reset_index().to_csv(
            OUT / "class1_source_year_profile.csv", index=False)
    source_profile = pd.read_csv(OUT / "class1_source_year_profile.csv")
    source_profile = source_profile.loc[source_profile.split.ne("test")]
    probabilities = []
    for name in results.version:
        with np.load(OUT / f"{name}_validation.npz") as data:
            p1 = data["probabilities"][:, 0]
            probabilities.append({"version": name, "mean_p1": p1.mean(),
                "actual_class1_prevalence": prior_val, "sum_p1": p1.sum(),
                "actual_class1_count": 66})
    pd.DataFrame(probabilities).to_csv(OUT / "probability_diagnostics.csv", index=False)
    effects, per_class = [], []
    previous = pd.read_csv(ROOT / "Analysis/severity_stage234/results.csv")
    for family in ["logistic", "lightgbm"]:
        before = previous.loc[(previous.model == family) & previous.n_train.eq(200002)].iloc[0]
        full = results.loc[results.version.eq(f"{family}_full_none")].iloc[0]
        weighted = results.loc[results.version.eq(f"{family}_full_sqrt")].iloc[0]
        effects.append({"family": family, "method": "full_vs_200k_unweighted",
            "delta_macro_f1": full.macro_f1 - before.macro_f1,
            "delta_log_loss": full.log_loss - before.log_loss,
            "class1_tp_after": full.class1_true_positive,
            "class1_fp_after": full.class1_false_positive})
        effects.append({"family": family, "method": "sqrt_weight_vs_full_unweighted",
            "delta_macro_f1": weighted.macro_f1 - full.macro_f1,
            "delta_log_loss": weighted.log_loss - full.log_loss,
            "delta_class1_recall": weighted.class1_recall - full.class1_recall,
            "delta_class1_precision": weighted.class1_precision - full.class1_precision,
            "class1_tp_after": weighted.class1_true_positive,
            "class1_fp_after": weighted.class1_false_positive})
    pd.DataFrame(effects).to_csv(OUT / "method_effects.csv", index=False)
    for name in results.version:
        table = pd.read_csv(OUT / f"{name}_classification.csv", index_col=0)
        for label in ["1", "2", "3", "4"]:
            item = table.loc[label].to_dict()
            item.update(version=name, label=label)
            per_class.append(item)
    pd.DataFrame(per_class).to_csv(OUT / "all_classes_comparison.csv", index=False)
    # Class1 score diagnostics are descriptive and do not select a threshold.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(results))
    names = [s.replace("_full_", "\n") for s in results.version]
    axes[0].bar(x-.16, results.class1_recall, width=.32, label="Recall")
    axes[0].bar(x+.16, results.class1_precision, width=.32, label="Precision")
    axes[0].set(xticks=x, xticklabels=names, ylabel="Class1 precision / recall", ylim=(0, .04))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    bars = axes[1].bar(x, results.class1_false_positive, color="#c96c52")
    axes[1].bar_label(bars, padding=3)
    axes[1].set(xticks=x, xticklabels=names, ylabel="False class1 predictions")
    fig.suptitle("Full training and mild weighting: 66 true class1 validation accidents")
    fig.tight_layout()
    fig.savefig(OUT / "class1_effects.png", dpi=160)
    columns = ["version", "macro_f1", "class1_precision", "class1_recall", "class1_f1",
               "class1_true_positive", "class1_false_positive", "class1_false_negative", "log_loss"]
    lines = ["1级事故专项处理：全量训练、温和权重、错误分析", "",
        "实验控制", "按先全量不加权、再全量温和加权、最后错误分析的顺序执行。",
        "训练1907547条，含1级12702条；验证669802条，含1级66条。既有数据划分与天气处理保持不变。",
        "特征为F-B（时间、地理、天气及缺失标记），不含设施和街道。测试集不预测。",
        "完整数据拟合的输入词表、低频池化和缩放在两种处理间复用；类别预测均使用四类概率argmax。",
        "平方根逆频率同时提升各少数等级的相对权重，并按训练样本加权均值归一为1。",
        f"分布差异：训练集1级比例{prior_train:.6%}，验证集{prior_val:.6%}，前者约为后者{prior_train/prior_val:.2f}倍。该变化可能影响误报和概率质量，类别权重不能消除此差异。",
        "相对2级权重：" + json.dumps(protocol["weights_relative_to_class2"], ensure_ascii=False),
        "实际均值为1的权重：" + json.dumps(protocol["weights_mean1"], ensure_ascii=False),
        "",
        "实测结果", results[columns].round(6).to_string(index=False), "",
        "不同措施的效用", pd.DataFrame(effects).round(6).to_string(index=False),
        "全量训练效用：增加真实1级案例的使用量，并扩大其他类别与地点覆盖；不会改变原始类别比例。",
        "其与20万版本的差值包含完整数据重新拟合词表/缩放的影响，属于完整训练规模实验，不是固定编码器的数据量纯因果效应。",
        "温和加权效用：在相同样本和输入表示上改变训练损失的关注程度；不会增加独立样本，可能提高召回并增加误报、损害概率。",
        "错误分析效用：定位漏报/误报、概率排序及时间地区来源结构；本身不改变模型，不应称其提高了准确率。",
        "",
        "同一记录上的加权收益与代价", pd.read_csv(OUT / "weighting_paired_effect.csv").to_string(index=False),
        "",
        "1级错误与概率诊断（不同模型分别如下）", json.dumps(details, ensure_ascii=False, indent=2),
        "1级的时间/来源构成：", source_profile.to_string(index=False),
        "训练1级中12176/12702（约95.86%）来自2020年Source1，而验证1级为Source2的62条和Source3的4条。",
        "这显示训练/验证1级组成存在显著差异；增加全量样本主要增加Source1案例，不能保证迁移到其他来源。",
        "来源仅作审计，不作为模型输入；观察到构成差异不能直接证明供应方标签定义发生变化，也不能独立证明模型失效的因果原因。",
        "概率总量诊断（概率之和仅为未校准模型估计，不能视为真实事故数）：",
        pd.DataFrame(probabilities).round(6).to_string(index=False),
        "",
        "错误案例及分组", "每个版本class1_cases.csv.gz包含全部真实1级和全部预测1级记录，附事故ID、来源、时间、地点和天气。",
        "class1_groups.csv按地区、来源、天气统计TP/FN/FP；class1_monthly.csv给出真实1级的逐月识别情况。",
        "概率分位、类别内排序、平均精确率(AP)、top1000命中数只作诊断，未据此调整阈值。",
        "",
        "限制与解释", "仅66条验证1级，不能用复制或重采样增加有效验证证据；结论是当前验证期的探索性比较。",
        "不将来源/地区关联视作因果；没有做滚动训练、严格时间回测、特征增量、阈值搜索或校准。",
        "平方根权重同时改变1/3/4级关注度，不能把整体指标变化全部归因于1级。",
        "分类指标与概率质量分别评价；未经校准的加权概率不能直接称为可靠置信度。",
        "验证：冻结代码校验值匹配；每版取20条原始错误案例，经重载后的特征构造/编码/模型计算，概率与保存结果一致。",
        "模型保持C=1和既定树参数；LR若500轮未收敛，按预先声明规则续算最多1500轮，见results的solver_extensions。",
        "模型包含分类器与CompactInputs，原始天气填补仍为上游依赖，尚不属于平台正式部署包。",
        "",
        "复现", 'python -u -c "import severity_class1 as s; s.main()"',
        "python -m severity_reports class1", "复现将覆盖本目录同名输出，不修改既有训练数据。"]
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(results[columns].round(6).to_string(index=False))


def priority123():
    """Rebuild the priority123 report from saved experiment outputs."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    ROOT=ROOT_DIRECTORY
    OUT=ROOT/"Analysis/severity_priority123"
    REF=ROOT/"Analysis/severity_facilities"
    def partial_report():
        results=pd.read_csv(OUT/"full_results.csv").set_index("version")
        before=json.loads((REF/"metrics.json").read_text())
        selected=results.loc["step1_tuned_full"]
        fields=["macro_f1","accuracy","log_loss","class1_tp","class1_fp","fit_seconds","model_MB"]
        delta={name:float(selected[name])-before[name] for name in fields}
        rows=[]
        for field in ["county","city","zipcode"]:
            row=results.loc["step2_drop_"+field]
            rows.append({"removed":field,**{name:row[name] for name in fields},
                "delta_macro_f1":row.macro_f1-selected.macro_f1,
                "delta_log_loss":row.log_loss-selected.log_loss,
                "delta_class1_fp":row.class1_fp-selected.class1_fp})
        cost=pd.read_csv(OUT/"step1_inner_search.csv").fit_eval_seconds.sum()
        lines=["前两步阶段报告（第三步尚在执行时可独立审阅）", "",
            "1.LightGBM有限调参", "内部选中31叶节点、最少300叶样本、274轮；原版31/100/200。",
            "原版："+json.dumps(before,ensure_ascii=False),
            "调参后相对变化："+json.dumps(delta,ensure_ascii=False),
            "第二种子Macro-F1："+str(results.loc["step1_tuned_seed2","macro_f1"]),
            "内搜索合计训练/预测时间："+str(cost)+"秒（不含共同数据准备）。",
            "效用：整体和概率损失小幅改善，3/4级有所改善；代价：模型更大、训练更久、1级误报增加，1级仍无正确识别。",
            "",
            "2.逐字段地理消融：参照为调参后40字段完整版",pd.DataFrame(rows).round(6).to_string(index=False),
            "结论：各单项删除均未提高Macro-F1。删除邮编损失最大；城市差异小于已观察种子差异，不作确定性结论。",
            "消融不单独调参，原州/经纬度、设施、天气及保留字段编码固定；没有改变测试集或自动替换基线。"]
        (OUT/"stage12_report.txt").write_text("\n".join(lines),encoding="utf-8")
    
    results=pd.read_csv(OUT/"full_results.csv")
    expected={"step1_tuned_full","step1_tuned_seed2","step2_drop_county","step2_drop_city","step2_drop_zipcode","step3_catboost_full"}
    assert expected.issubset(set(results.version)),"Sequential experiments not complete"
    baseline=json.loads((REF/"metrics.json").read_text())
    source_report=pd.read_csv(REF/"classification.csv",index_col=0)
    for label in [1,2,3,4]:
        for m in ["precision","recall","f1-score"]:
            baseline[f"class{label}_{m}"]=source_report.loc[str(label),m]
    baseline["version"]="reference_facilities_200"
    all_results=pd.concat([pd.DataFrame([baseline]),results],ignore_index=True)
    all_results.to_csv(OUT/"all_comparison.csv",index=False)
    by=all_results.set_index("version")
    contrasts=[("step1_tuning","step1_tuned_full","reference_facilities_200"),
        ("step1_seed_stability","step1_tuned_seed2","step1_tuned_full")]+[
        ("step2_drop_"+f,"step2_drop_"+f,"step1_tuned_full") for f in ["county","city","zipcode"]]+[
        ("step3_algorithm","step3_catboost_full","step1_tuned_full")]
    deltas=[]
    for step,new,old in contrasts:
        entry={"step":step,"candidate":new,"reference":old}
        for metric in ["macro_f1","accuracy","log_loss","class1_tp","class1_fp","model_MB","fit_seconds"]:
            entry["delta_"+metric]=by.loc[new,metric]-by.loc[old,metric]
        for c in [2,3,4]:
            entry[f"delta_class{c}_f1"]=by.loc[new,f"class{c}_f1-score"]-by.loc[old,f"class{c}_f1-score"]
        deltas.append(entry)
    pd.DataFrame(deltas).to_csv(OUT/"step_gains_losses.csv",index=False)
    # Same-record class1 tradeoffs are measured rather than inferred from aggregate counts.
    paired=[]
    for step,new,old in contrasts:
        old_file=REF/"validation.npz" if old=="reference_facilities_200" else OUT/f"{old}_validation.npz"
        with np.load(old_file) as a,np.load(OUT/f"{new}_validation.npz") as b:
            assert np.array_equal(a["task_row"],b["task_row"]) and np.array_equal(a["true"],b["true"])
            assert len(b["true"])==669802
            assert np.isfinite(b["probabilities"]).all() and np.allclose(b["probabilities"].sum(axis=1),1)
            y,p,q=a["true"],a["predicted"],b["predicted"]
            paired.append({"step":step,"recovered_class1":int(((y==1)&(p!=1)&(q==1)).sum()),
                "lost_class1":int(((y==1)&(p==1)&(q!=1)).sum()),
                "new_false_class1":int(((y!=1)&(p!=1)&(q==1)).sum()),
                "removed_false_class1":int(((y!=1)&(p==1)&(q!=1)).sum())})
    pd.DataFrame(paired).to_csv(OUT/"paired_class1_tradeoffs.csv",index=False)
    search=pd.read_csv(OUT/"step1_inner_search.csv")
    cat_search=pd.read_csv(OUT/"step3_catboost_inner.csv")
    selected=json.loads((OUT/"step1_selected.json").read_text(encoding="utf-8"))
    cat_selected=json.loads((OUT/"step3_selected.json").read_text(encoding="utf-8"))
    slim=["version","macro_f1","accuracy","log_loss","class1_tp","class1_fp","class3_recall","class4_recall","fit_seconds","model_MB"]
    lines=["优先级1/2/3顺序实验：每步收益与损失", "",
        "共同口径", "原道路设施版为40个特征，训练1907547条、验证669802条；1级验证66条。原基线和测试集保留。",
        "参数选择使用2016年至2020-10前（且标签结束时间早于截止）的1726227条训练记录、2020Q4的179942条验证记录。",
        "该内部窗口只含31条1级，不能主要依靠1级细微差异选模。天气填补、站点参考和类别词表均在内部训练窗口重拟合。",
        "道路设施从逐行核验的原设施矩阵映射恢复，非用0占位。内部天气为保守冻结训练站点模式；完整2021比较沿用原准备值，两种模式不同是迁移限制。",
        "",
        "第一步：LightGBM有限调参", "9组叶节点/最小叶样本组合，加原200轮控制；上限600轮，内部logloss提前停止40轮。参数胜出按内部Macro-F1、logloss、较少轮数依次决定。",
        "选择结果："+json.dumps(selected,ensure_ascii=False,indent=2),
        "内部搜索成本（包含训练及内部预测）："+str(search.fit_eval_seconds.sum())+"秒。",
        "2021全量候选及第二种子确认：",by.loc[["reference_facilities_200","step1_tuned_full","step1_tuned_seed2"],slim[1:]].round(6).to_string(),
        "调参若只改善内部时期而未改善2021，必须视为迁移未证实，不按2021继续反向搜索参数。第二种子只是初步敏感性检查，不是统计显著性检验。",
        "",
        "第二步：逐字段地理消融", "从第一步选定配置出发，独立移除county/city/zipcode，每次只移除一个；保留州、经纬度、其余地理字段及道路设施，39个输入。",
        "各消融不单独调参，原类别编码和天气值固定；因此衡量固定配置的字段增量，而非每个输入方案充分调优后的上限。",
        by.loc[["step1_tuned_full","step2_drop_county","step2_drop_city","step2_drop_zipcode"],slim[1:]].round(6).to_string(),
        "单次微小变化需结合种子波动与后续时间验证，不能凭小数点后差异直接宣布某字段无用。",
        "",
        "第三步：CatBoost挑战者", "CatBoost1.2.8安装于项目Analysis/model123_vendor；深度6/8两组，最多400轮，MultiClass停止40轮。数据准备CPU6线程，正式模型在兼容性校验通过的RTX5060 Laptop GPU上训练，border_count=254。",
        "类别映射还原为字符串供CatBoost原生处理，不手工独热；与LightGBM使用同样40字段和相同低频池化规则。",
        "CatBoost使用counter_calc_method=SkipTest，验证类别不参与Counter统计。依赖就绪后仅续跑第三步；前两步冻结代码保存为stage12_code_snapshot.py，CPU初跑快照与协议也保留，正式GPU阶段哈希与控制见step3_gpu_protocol.json。CPU首候选在100轮时已用2分55秒，未完成且未用于选模；该额外耗时不计入GPU结果表。",
        "设置max_ctr_complexity=1以控制类别交互和资源。两框架搜索预算不同，仅是限定预算的流水线比较，不是算法优劣定论。",
        "选择结果："+json.dumps(cat_selected,ensure_ascii=False,indent=2),
        "CatBoost内部搜索训练/预测成本："+str(cat_search.fit_eval_seconds.sum())+"秒。",
        by.loc[["step1_tuned_full","step3_catboost_full"],slim[1:]].round(6).to_string(),
        "",
        "汇总",all_results[slim].round(6).to_string(index=False),
        "每步相对明确参照的变化（正负号需结合指标方向）：",pd.DataFrame(deltas).round(6).to_string(index=False),
        "同一事故上的1级收益与误报代价：",pd.DataFrame(paired).to_string(index=False),
        "",
        "本轮取舍", "第一步：全量调参版Macro-F1为0.350095，较原设施版增加0.002172，logloss减少0.001308；代价为1级误报增加108、压缩研究包约3.10→4.19MB，训练时间增加。第二种子为0.348967，仅作波动参考，未对原版做配对的第二种子比较，不称统计显著改进。",
        "第二步：单删县、城市、邮编均未改善Macro-F1；邮编删除损失最大。城市差异仅约0.000577，小于调参版两种子之间约0.001128的差距，暂不据此宣布城市必要或无用。",
        "第三步：有限预算GPU CatBoost为0.331746，低于调参LightGBM；体积和1级误报较小，但4级召回从约8.11%降至2.92%。仅保留为对照，不据此认定CatBoost在更广配置下必然较差。",
        "所有本轮完整验证版本的1级正确数仍为0，尚未解决1级识别。建议保留调参后40字段版作为后续主力候选、去城市版作为输入精简候选；原基线不替换，最终测试仍待锁定方案。",
        "",
        "资源与解释限制", "fit_seconds为模型fit计时，未含通用数据准备、缓存读取、文件压缩；CatBoost Pool构建亦不计入，不能当作全流程部署成本。LightGBM为CPU、CatBoost为GPU，不把耗时差归因为算法快慢；GPU浮点归约也可能带来少量非确定性。依赖下载和中断的CPU初跑是额外执行成本。",
        "压缩joblib大小为研究包体积，不等于推理内存。模型包仍依赖上游天气处理和相应Python模块，尚非完整平台发布包。",
        "保留统一平均权重1、不做类别加权、重采样、阈值搜索、概率校准或测试预测。参数/特征搜索扩大会消耗验证信息，本轮后应锁定候选再做独立确认。",
        "原数据跨边界回归训练约定保留在完整训练中，内部时间窗口采用严格结束时间规则；Severity实际发布时间不可核验。",
        "所有实验作为研究候选独立保存，不自动覆盖或提升为正式基线。",
        "",
        "文件", "protocol.json、inner_cohort.json、step1_inner_search.csv、step3_catboost_inner.csv、full_results.csv、step_gains_losses.csv、各版本模型/验证预测/分类报告与混淆矩阵。",
        "验证：各版本同一完整验证记录及标签，概率有限且归一；原始记录经重载流水线的一致性、删除字段不变性及原对照哈希均已核验。",
        "另已使用20条真实验证记录，核对6个模型的原始字段→重载流水线→保存验证概率的一致性；冻结阶段代码哈希均匹配。CatBoost分类器另导出step3_catboost_full.cbm，预处理仍需joblib词表及上游天气流程。",
        "复现：先安装CatBoost1.2.8至Analysis/model123_vendor，再运行python -u -c \"import severity_priority123 as s; s.main()\"，随后python -m severity_reports priority123。会覆盖本实验目录同名输出。"]
    (OUT/"report.txt").write_text("\n".join(lines),encoding="utf-8")
    print(all_results[slim].round(6).to_string(index=False))
    print("DELTAS\n"+pd.DataFrame(deltas).round(6).to_string(index=False))


def rolling():
    """Rebuild the rolling report from saved experiment outputs."""
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ROOT = ROOT_DIRECTORY
    OUT = ROOT / "Analysis/severity_rolling"
    def diagnostics():
        raw = pd.read_csv(OUT / "month_source_state_labels.csv")
        by = raw.pivot_table(index=["month", "source"], columns="severity", values="n", aggfunc="sum", fill_value=0).reindex(columns=[1,2,3,4],fill_value=0)
        by["n"] = by.sum(axis=1)
        by["class1_pct"] = by[1] / by.n * 100
        by.reset_index().to_csv(OUT / "source_month_prevalence.csv", index=False)
        source1 = by.reset_index().query("source == 'Source1' and month >= '2020-01' and month < '2021-01'")
        pair = pd.read_csv(OUT / "matched_county_month_source_rates.csv")
        keys = ["month", "state", "county"]
        a = pair.loc[pair.source.eq("Source1") & pair.n.ge(30)].set_index(keys)
        b = pair.loc[pair.source.eq("Source2") & pair.n.ge(30)].set_index(keys)
        both = a[["n", "class1", "class1_rate"]].join(b[["n", "class1", "class1_rate"]], how="inner", lsuffix="_s1", rsuffix="_s2").reset_index()
        both["year"] = both.month.str[:4]
        matched = []
        for year, g in both.groupby("year"):
            weights = np.minimum(g.n_s1, g.n_s2)
            matched.append({"year": year, "shared_county_months": len(g), "s1_n": int(g.n_s1.sum()),
                "s2_n": int(g.n_s2.sum()), "s1_class1": int(g.class1_s1.sum()), "s2_class1": int(g.class1_s2.sum()),
                "s1_standardized_class1_pct": np.average(g.class1_rate_s1, weights=weights)*100,
                "s2_standardized_class1_pct": np.average(g.class1_rate_s2, weights=weights)*100})
        matched = pd.DataFrame(matched)
        matched.to_csv(OUT / "matched_source_summary.csv", index=False)
        # Existing baseline error profiles: validation rows only, not retrained here.
        trace = []
        for chunk in pd.read_csv(ROOT / "Analysis/severity_stage234/trace.csv.gz",
                                  usecols=["task_row", "base_row", "split"], chunksize=200_000):
            trace.append(chunk.loc[chunk.split.eq("val"), ["task_row", "base_row"]])
        trace = pd.concat(trace).set_index("task_row")
        cache_index = json.loads((OUT / "cache_index.json").read_text())
        frames = [pd.read_pickle(OUT / "raw_cache" / f)[["base_row", "source", "state", "county", "start_time"]]
                  for f in cache_index["2021"]]
        metadata = pd.concat(frames).set_index("base_row")
        profile = []
        baseline_strata = []
        for name in ["lightgbm_full_none", "logistic_full_none"]:
            with np.load(ROOT / "Analysis/severity_class1" / f"{name}_validation.npz") as data:
                p = pd.DataFrame({"true": data["true"], "predicted": data["predicted"]}, index=data["task_row"])
            p = p.join(trace).join(metadata, on="base_row")
            assert p.source.notna().all() and len(p) == 669802
            p["month"] = p.start_time.dt.strftime("%Y-%m")
            p["actual1"] = p.true.eq(1).astype(int)
            p["tp1"] = (p.true.eq(1) & p.predicted.eq(1)).astype(int)
            p["fp1"] = (p.true.ne(1) & p.predicted.eq(1)).astype(int)
            strata = p.groupby(["month", "state", "county", "source"], observed=True).agg(
                n=("true", "size"), class1_n=("actual1", "sum"), class1_tp=("tp1", "sum"), class1_fp=("fp1", "sum")).reset_index()
            strata["model"] = name
            strata["class1_false_positive_rate"] = strata.class1_fp / (strata.n - strata.class1_n).replace(0, np.nan)
            baseline_strata.append(strata)
            for dimension in ["source", "state", "month"]:
                for value, g in p.groupby(dimension, observed=True):
                    positives = int(g.true.eq(1).sum())
                    tp = int((g.true.eq(1)&g.predicted.eq(1)).sum())
                    profile.append({"model": name, "dimension": dimension, "value": value, "n":len(g),
                        "class1_n": positives, "class1_tp": tp, "class1_fp": int((g.true.ne(1)&g.predicted.eq(1)).sum()),
                        "class1_recall": tp/positives if positives else np.nan})
        pd.DataFrame(profile).to_csv(OUT / "existing_baseline_group_errors.csv", index=False)
        pd.concat(baseline_strata).to_csv(OUT / "existing_baseline_county_month_source_errors.csv", index=False)
        return source1, matched
    
    source1, matched = diagnostics()
    result = pd.read_csv(OUT / "rolling_results.csv")
    assert len(result) == 6
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((ROOT / "severity_rolling.py").read_bytes()).hexdigest() == protocol["code_sha256"]
    paired = []
    for quarter, group in result.groupby("quarter"):
        a, b = group.set_index("window").loc["expanding"], group.set_index("window").loc["recent12"]
        with np.load(OUT / f"{quarter}_expanding_validation.npz") as x, np.load(OUT / f"{quarter}_recent12_validation.npz") as y:
            assert np.array_equal(x["base_row"], y["base_row"]) and np.array_equal(x["true"], y["true"])
            n = len(x["true"])
        paired.append({"quarter": quarter, "same_validation_rows": n,
            "recent_minus_expanding_macro_f1": b.macro_f1 - a.macro_f1,
            "recent_minus_expanding_class1_recall": b.class1_recall - a.class1_recall,
            "recent_minus_expanding_class1_fp": int(b.class1_fp-a.class1_fp)})
    pd.DataFrame(paired).to_csv(OUT / "paired_window_comparison.csv", index=False)
    # Source-specific recall across folds must be weighted by actual class1 counts.
    pooled = []
    for window, group in result.groupby("window"):
        n1 = int(group.val_class1.sum())
        tp = int(group.class1_tp.sum())
        fp = int(group.class1_fp.sum())
        pooled.append({"window": window, "val_class1": n1, "class1_tp": tp, "class1_fp":fp,
            "pooled_class1_recall": tp/n1 if n1 else np.nan, "pooled_class1_precision": tp/(tp+fp) if tp+fp else 0,
            "note": "Quarter class proportions differ; pooled values dominated by high-support quarters"})
    pd.DataFrame(pooled).to_csv(OUT / "pooled_class1_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(source1.month.str[-2:], source1[1], color="#6699bb")
    axes[0].set(xlabel="Month in 2020", ylabel="Recorded class1 accidents (Source1)", title="Strong concentration in February-June")
    pivot = result.pivot(index="quarter", columns="window", values="macro_f1")
    pivot.plot.bar(ax=axes[1], rot=0)
    axes[1].set(ylabel="Validation Macro-F1 (fixed 4 classes)", xlabel="Validation quarter", title="Same-quarter window comparison")
    axes[1].legend(title="Training window")
    fig.tight_layout()
    fig.savefig(OUT / "diagnostic_and_rolling.png", dpi=160)
    card_count = len(pd.read_csv(OUT / "manual_review_cards.csv"))
    lines = ["时间/来源/地区诊断与训练期滚动验证报告", "",
        "工作1：分组诊断", "范围为天气规则筛选后的2016-2021年事故；时间按原始开始时间，不采用原主实验的跨边界回归train规则。",
        "Source1在2020年的逐月等级构成：", source1.to_string(index=False), "",
        "同县、同月且两来源各至少30条的Source1/Source2对照：", matched.round(5).to_string(index=False),
        "标准化使用两来源样本数最小值作为共同分层权重，比较相同县/月组合；不控制具体道路、事故类型或车流量，不能视为来源的因果效应。",
        "主基线的source/state/month分组漏报与误报见existing_baseline_group_errors.csv。没有真实1级的组召回率为空，不当作0或100%。",
        "",
        "工作2：滚动回测", "主基线LightGBM的参数、F-B特征和不加权设置保持固定；只比较训练窗口策略。",
        "验证窗口固定为2020Q2/Q3/Q4；训练分别为2016年至截止、最近12个月；每组使用全部符合规则的训练记录。",
        "训练开始和结束均在截止前，时间截止处未结束的事故不纳入当轮训练；模型标签实际发布时间未知，不能声称完全复现当时可得标签。",
        "每轮重新拟合天气分组中位数、全局中位数、站点观测参考及类别编码；验证时不纳入验证观测池。",
        "此为保守的冻结站点参考模式，不同于原批次预处理可参考当前批次观测的规则；结果用于窗口之间比较，不直接与2021主验证分数排高低。",
        result.round(6).to_string(index=False), "",
        "逐季度成对差异（近期减扩展）：", pd.DataFrame(paired).round(6).to_string(index=False),
        f"结果解释：近期窗口在{sum(p['recent_minus_expanding_macro_f1'] > 0 for p in paired)}/3个季度的Macro-F1高于扩展窗口，未显示稳定优势。",
        f"六组回测合计正确识别1级{int(result.class1_tp.sum())}次（同季度两组使用相同记录，不能当作独立事件数）。本轮不据此替换现有基线，也不能推断1级在其他特征/模型下绝对不可预测。",
        "总体1级汇总：", pd.DataFrame(pooled).round(6).to_string(index=False),
        "季度样本比例不同，不能只看汇总结果或简单平均召回率宣布窗口胜出；优先检查每季和每来源的稳定性。",
        "窗口策略同时改变训练规模与历史组成，本轮不能把收益单独归因为较新数据。",
        "",
        "人工核查（不会阻塞已完成实验）", f"manual_review_cards.csv准备了{card_count}条2020/2021年不同来源的1级样例，每组取原始顺序前至多8条，非随机代表样本。",
        "1. 核对数据来源方对Severity=1的正式定义、字段口径、2020年2-6月的采集或映射规则是否有变更。Source1/2/3的身份映射若无官方依据，不自行猜测。",
        "2. 看人工卡片的原始描述和时空信息，记录明显字段冲突、施工/封路等事件类型差异或重复上报疑点；描述本身不足以确立最终等级。",
        "3. 仅有权威佐证时填写human_label，并在review_note写依据；不直接改动原始CSV或按模型预测反向修正标签。",
        "本地数据可以证明分布变化，不能独立确认其是实际交通变化还是分级/采集变化。若无法取得来源文档，报告保留此不确定性，无需凭主观强行重标。",
        "",
        "文件与验证", "冻结协议protocol.json；预测npz、各折分类/混淆/分组/填补日志与研究模型均保留。",
        "协议代码哈希核对通过，各季度两窗口的验证记录和标签完全一致，输出概率有限且和为1；训练期/验证观测隔离已用小样本核验。",
        "现有2021基线模型和登记表未修改；未计算2022/2023测试集预测；六组之外没有调参或根据结果更改窗口。",
        "复现：python -u -c \"import severity_rolling as s; s.main()\"；python -m severity_reports rolling。复现覆盖本实验目录同名输出。"]
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(result.round(6).to_string(index=False))
    print("MATCHED\n" + matched.round(6).to_string(index=False))


def diagnostic12():
    """Rebuild the diagnostic12 report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from severity_diagnostic12 import OUT, ROOT, dump
    def markdown(frame):
        def cell(x): return str(x).replace('|','/').replace('\n',' ')
        return '\n'.join(['| '+' | '.join(map(cell,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+['| '+' | '.join(map(cell,row))+' |' for row in frame.itertuples(index=False,name=None)])
    
    verification=json.loads((OUT/'verification.json').read_text())
    assert all(verification[k] for k in ['protected_hashes_unchanged','code_hash_matches','no_test_rows_loaded','no_event_candidate_overlap','probabilities_and_reload_parity'])
    matched=pd.read_csv(OUT/'matched_scores.csv'); coverage=pd.read_csv(OUT/'matched_coverage.csv')
    support=pd.read_csv(OUT/'historical_class1_coverage.csv'); scores=pd.read_csv(OUT/'temporal_scores.csv')
    cohorts=json.loads((OUT/'cohorts.json').read_text()); intervals=json.loads((OUT/'paired_week_intervals.json').read_text())
    rows=pd.read_csv(OUT/'matched_rows.csv.gz'); within=[]
    for (split,level),block in rows.groupby(['split','match']):
        keys=['source','calendar_month','state']+(['county'] if level=='county' else [])
        auc=[]; pairs=[]
        for _,g in block.groupby(keys,dropna=False):
            y=g.severity.eq(1).to_numpy(); auc.append(roc_auc_score(y,g.p12)); pairs.append(int(y.sum()*(~y).sum()))
        within.append({'split':split,'match':level,'strata':len(auc),'mean_within_stratum_auc':np.mean(auc),'pair_weighted_within_stratum_auc':np.average(auc,weights=pairs),'positive_negative_pairs':sum(pairs)})
    pd.DataFrame(within).to_csv(OUT/'within_stratum_auc.csv',index=False)
    all_scores=scores.loc[scores.scope.eq('all')]
    deltas=[]
    for fold,g in scores.groupby('fold'):
        for scope,h in g.groupby('scope'):
            ref=h.loc[h.method.eq('model')].iloc[0]
            for _,row in h.loc[~h.method.eq('model')].iterrows():
                deltas.append({'fold':fold,'scope':scope,'comparison':'model minus '+row.method,**{k:ref[k]-row[k] for k in ['log_loss','brier','macro_f1','class1_ap','class3_recall','class4_recall']}})
    pd.DataFrame(deltas).to_csv(OUT/'model_minus_prior.csv',index=False)
    fits={c['fold']:json.loads((OUT/f"{c['fold']}_binary_fit.json").read_text()) for c in cohorts}
    findings='''本轮实证判断：
1. 同来源、年月、县匹配覆盖63/66条验证一级；训练条件AUC0.88055，验证0.46880；进一步只比层内一级/二级对，按配对数加权AUC从0.86390降至0.43567。州匹配覆盖66/66，未来层内加权AUC0.50250。来源/地区构成控制后，当前模型仍未显示稳定未来排序。
2. 验证一级有51/66与历史一级共享来源/县，只有20/66共享来源/县/季节月份；不能全归因于地理未覆盖。二级对应覆盖率亦保留作参照，一级覆盖并非所有层面都比二级更差。
3. 严格2021训练1905582、验证670915，较旧669802验证多出1113条此前跨界回流训练的2021记录；不将新旧指标直接解释为模型优化损失。训练开始早于截止但结束未到的827条剔除，候选事件关联再剔除25条。2020Q4相应剔除265及24条。
4. 严格2021一级TP0/FP982；三级召回49.83%、四级7.82%。条件一级/二级训练样本内AUC0.99183，未来0.46738，支持存在较强拟合/迁移落差，不能据此区分具体成因或推断数据必然错标。
5. 严格2021模型Logloss0.431226/Brier0.251937，近期90天比例0.423253/0.219895；模型减近期比例Logloss的周块重采样95%区间[-0.00635,0.02068]跨零，不能宣称近期比例的Logloss优势已获稳健确认。Brier差区间[0.02204,0.04109]为正。2020Q4模型Logloss更好但Brier较差，优势不一致。
6. 分来源近期比例两窗总体Logloss约0.288/0.290，远低于混合模型，但主要受Source1占比及其近期等级构成支配。严格2021 Source2模型Logloss0.490435，优于该来源比例0.686743；Source3模型0.347935，优于0.611893。比例基线最大概率全判二级，三级/四级召回均0，不能直接替换模型。
7. 更值得推进的是明确目标来源/标签时点，并以近期来源比例为参照，检验现有特征提供的增量；来源已知时可设计有收缩约束的来源条件校准/残差模型，作为新实验而非立刻上线。现有一级排序弱时不优先继续加权或调阈值。目标来源一级样本与预测时可用现场信息仍为数据补充重点。
'''
    report='''一级/二级匹配诊断与严格时间、疑似事件组隔离评估（2026-12-07）

完成范围：现有2016—2021历史任务样本；未读取2022/2023测试记录、未替换默认模型或基线。

一、来源×年月×地区匹配诊断
在既有runtime的训练/验证样本中分别保留所有可匹配一级，并在每个来源×年月×县（另报州）层选至多5倍二级。二级层内无放回，固定种子。
分数P1/(P1+P2)仅作一级/二级条件诊断；抽样改变占比，匹配AP不能与全验证AP直接比较。匹配保留率与层数如下：
'''+coverage.to_string(index=False)+'\n\n匹配后的条件排序：\n'+matched.to_string(index=False)+'\n\n层内AUC（减少地区/月份组成差异影响；仍为描述性分析）：\n'+pd.DataFrame(within).to_string(index=False)+'''

matched_feature_differences.csv记录数值/设施字段标准化均值差，类别编码不作距离。差异不证明因果或标签正确性；层内二级不足时比例不足1:5，合并均值仍可能受层权重差异影响。县/州两种匹配是预先指定的覆盖敏感性诊断，不按结果挑选。

验证一级是否被历史训练一级覆盖（不是所有训练记录的覆盖；季节月份忽略年份）：
'''+support.to_string(index=False)+'''

二、严格时间和疑似事件组评估
两个固定窗口：2020-10-01前训练→2020Q4；2021-01-01前训练→2021。
训练start/end均早于截止，不沿用跨界回流；实际标签发布时间未知，end仅为保守可用性代理。
按经纬度保留3位小数同位置格、连续起报间隔<=24小时连接为候选事件组，忽略来源；训练组若出现在验证中则剔除训练成员。此规则可能合并不同事故，也可能漏掉相邻格/同事故位置变化，不能视为已确认事件身份，更不能保证完全无泄漏。
每窗重新拟合训练期FrozenWeather与类别词表，保留40个真实字段及固定274轮配置；不搜索、不加权、不校准、不调阈值。
'''+json.dumps(cohorts,ensure_ascii=False,indent=2)+'''

模型与训练历史比例、近期90天比例、近期90天分来源比例比较（0.5平滑；比例仅来自该窗隔离后的训练记录）：
'''+all_scores[['fold','method','n','log_loss','brier','macro_f1','class1_n','class1_ap','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False)+'''

完整按来源/月分解见temporal_scores.csv；相同窗口同一人群的模型减基线见model_minus_prior.csv。分来源比例需要知道Source，仅为诊断基线，不代表手动输入平台已知其Source。
500次配对日历周块重采样区间见paired_week_intervals.json；只描述当前数据变化，不构成独立显著性/全国泛化证明。

一级/二级训练拟合与未来排序：
'''+json.dumps(fits,ensure_ascii=False,indent=2)+'''

解释与后续限制：
1. 训练期表现含样本内拟合乐观偏差，即使训练排序较好也不能证明存在可迁移信号；未来下降可能同时包括过拟合、来源/时期/地域/标签变化。
2. 若匹配后未来层内AUC仍接近或低于0.5，说明现有模型在可比人群中的排序仍弱，不能仅凭总体来源构成解释失败；少数一级的结论尤其不稳定。
3. 不把一个模型未学到信号推断为任何模型都不可能学到；也不把等级差异直接判成错误标签。
4. 2020Q4和2021均已被之前开发查看，且274轮配置曾在2020Q4选定。因此本轮修正评估流程，仍属于开发诊断。独立确认应在冻结目标、字段、预处理、指标和容差之后进行。
5. 统一预处理、时间/事件隔离和词表重拟合同时修正，与旧结果差异不能单独归因于其中一项。全验证总体得分必须结合来源、每级召回和简单概率基线；不因准确率高或总体logloss降低就自动推广。

验证：既有ID/标签/真实设施逐行对齐；无2022/2023记录；训练结束时间早于截止；base_row和候选事件组无训练/验证交集；概率有限归一；模型包重载25条原始记录与缓存一致；基线与现有runtime哈希不变。未启动HTTP服务。
'''
    (OUT/'report.txt').write_text(findings+'\n\n'+report,encoding='utf-8')
    entry='\n\n## 2026-12-07 一级/二级匹配诊断与严格时间、疑似事件组评估\n\n完成severity_diagnostic12.py与summarize_severity_diagnostic12.py，详见Analysis/severity_diagnostic12/report.txt及固定protocol.json。\n\n匹配覆盖及条件排序：\n\n'+markdown(coverage)+'\n\n'+markdown(matched)+'\n\n层内AUC：\n\n'+markdown(pd.DataFrame(within))+'\n\n严格时间评估（统一训练期冻结天气/词表、40真实字段、固定274轮）：\n\n'+markdown(all_scores[['fold','method','log_loss','brier','macro_f1','class1_n','class1_ap','class1_tp','class1_fp','class3_recall','class4_recall']])+'\n\n训练start/end均早于截止，疑似事件按3位小数位置与连续24小时间隔成组并剔除跨集训练组；实际发布时间未知、位置近似匹配可能错合并/漏关联，不声称彻底解决事件泄漏。重拟合训练期天气和类别词表，与旧版差异混合多个流程修正。历史比例、近期90天比例、近期90天分来源比例均只用训练标签，来源基线仅作诊断。500次日历周配对块重采样区间与来源/月分解已保留。\n\n匹配AP受抽样比例影响，不能与全验证直接比较；训练排序为样本内，不能视为泛化。两个窗口已用于之前开发且274轮曾在2020Q4选择，本轮不是独立确认。保持原模型和登记表，2022/2023最终测试未读取或预测。保护哈希、概率归一、训练/验证行及候选组隔离、重载原始记录概率一致验证通过。\n'
    progress=ROOT/'进度记录.md'; text=progress.read_text(encoding='utf-8')
    heading='## 2026-12-07 一级/二级匹配诊断与严格时间、疑似事件组评估'
    if heading not in text: progress.write_text(text+entry+'\n'+findings,encoding='utf-8')
    elif '同来源、年月、县匹配覆盖63/66条验证一级' not in text: progress.write_text(text+'\n'+findings,encoding='utf-8')
    print(all_scores[['fold','method','log_loss','brier','macro_f1','class1_ap','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False))
    print(matched.to_string(index=False)); print(pd.DataFrame(within).to_string(index=False))


