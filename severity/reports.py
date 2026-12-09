"""Saved-output severity reports."""
from severity import ROOT as ROOT_DIRECTORY, historical_sha256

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


def calibration():
    """Rebuild the calibration report from saved experiment outputs."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT=ROOT_DIRECTORY
    OUT=ROOT/'Analysis/severity_calibration'
    
    r=pd.read_csv(OUT/'temporal_scores.csv')
    selected=r.loc[r.fold.eq('2021') & r.model.eq('tuned')]
    methods=['raw','temperature','class_bias']
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    colors=['#233B50','#336B87','#C28E54']; groups=['all','source:Source1','source:Source2','source:Source3']
    for i,m in enumerate(methods):
        rows=selected.loc[selected.method.eq(m)].set_index('group')
        axes[0].bar(np.arange(4)+(i-1)*.24,[rows.loc[g,'log_loss'] for g in groups],width=.24,label=m,color=colors[i])
        axes[1].bar(np.arange(2)+(i-1)*.24,[rows.loc['all','class3_recall']*100,rows.loc['all','class4_recall']*100],width=.24,label=m,color=colors[i])
    axes[0].set(xticks=np.arange(4),xticklabels=['All','Source1','Source2','Source3'],ylabel='Log loss (lower is better)',title='Probability loss by source')
    axes[1].set(xticks=np.arange(2),xticklabels=['Grade 3','Grade 4'],ylabel='Recall (%)',title='Classification trade-off')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,fontsize=8); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Frozen tuned40 model: calibration H1 2021, evaluation H2 2021',fontsize=12)
    fig.savefig(OUT/'calibration_tradeoffs.png',dpi=170); plt.close(fig)
    delta=pd.read_csv(OUT/'calibration_gains_losses.csv')
    overview=r.loc[r.group.eq('all'),['fold','model','method','n','log_loss','brier','macro_f1','class1_n','class3_recall','class4_recall']]
    text='''

本轮实证结论：
1. 2021校准310638条（1级22条）、后续评估359055条（1级44条），边界剔除109条；2020Q4校准113220条（1级27条）、后续66047条（1级4条），边界剔除675条。1级不足以支持精细校准准确性承诺，较早窗口尤其薄弱。
2. 主力2021H2原始Log loss0.396633/Brier0.232118，温度缩放后0.390017/0.229832；Macro-F1保持0.340652、3级召回0.423674、4级0.062221。较早基线Dec2020 Log loss0.420198→0.405372，提示整体收益在两个窗口出现。不是独立确认或显著性证明。
3. 类别偏置主力Log loss进一步降至0.335667、Brier0.184780，但Macro-F1降至0.263976，3级召回42.37%→6.33%，4级6.22%→0.40%。这是整体概率损失与少数类决策取舍，不能简单宣布更优或算法失败。
4. 全局校准掩盖来源代价：主力温度缩放使Source2的Log loss增加0.020468、Source3增加0.004187；偏置分别增加0.190149、0.089488。较早窗口亦有Source2/3退化。故不自动提升任何校准器，默认接口仍未校准版本；要根据平台目标来源决定可接受收益/损失。
5. 主力H2平均P1原0.000375，温度后0.000056，实际占比0.000123；总体收缩并非各级概率都更准确。所有方法1级TP仍0。温度不能修复原最大概率判断；偏置同样未恢复1级。
6. 主力原模型Log loss0.396633略优于近期校准段等级比例基线0.406514；近期比例Brier0.207689反而优于原模型0.232118，说明不能只用一种指标评价额外信息价值。训练历史比例Log loss0.505360，更差，反映类别构成变化。校准不自动解决来源规则差异。
7. 建议保留原概率为开发参照、温度版为整体概率候选；下一轮优先确认目标平台的来源/时期适用范围、统一预处理，并对来源退化预设验收条件。暂不按本次后续表现反向搜正则/温度参数，不使用测试集继续迭代。正式推广前仍需未参与选择的确认数据。
'''
    with (OUT/'report.txt').open('a',encoding='utf-8') as f: f.write(text)
    section='''

## 2026-12-07 概率诊断与时间分离校准完成

先写入累计尝试/失败复盘，再运行severity_calibration.py、summarize_severity_calibration.py。成果Analysis/severity_calibration：report.txt、raw_diagnostics_month_source.csv、temporal_scores.csv、calibration_gains_losses.csv、reliability_bins.csv、cohorts.json、固定协议与验证、6个校准器及后续概率缓存、calibration_tradeoffs.png。

冻结原设施200轮及主力274轮模型；2021H1校准/H2评估两模型，2020Q4固定200轮模型以Oct-Nov校准/Dec评估作早期对照。校准段end_time<评估起点，核对模型训练/校准/评估base_row无重叠。2021仅使用val集合，按旧规则回流训练的跨界记录不参与校准与评估。非完全独立测试，仍受旧天气模式、实际标签发布时间未知和近似事件匹配局限。

方法固定原概率、单温度T∈[0.1,10]、零和类别偏置（3自由度，L2=0.01不搜索），并比较训练历史比例及校准段近期比例（0.5平滑）。概率按月份/Source诊断，可靠性分箱额外细分低概率段，报告各类AP、实际数、均值偏差、Brier、召回、TP/FP。校准器仅在校准段优化；没有重新训练或接触最终测试集。

'''+overview.to_string(index=False)+'\n'+text+'''
验证：所有优化收敛，温度保持argmax不变，保存校准器重载一致，概率有限且归一，原模型哈希不变、执行代码与协议哈希匹配。默认severity_probability.py未改，校准包标注开发实验，未声明经过独立验证。当前概率API仍输出probability_calibrated=false。图用于展示收益/来源退化与少数类召回取舍。
'''
    progress=ROOT/'进度记录.md'
    if '## 2026-12-07 概率诊断与时间分离校准完成' not in progress.read_text(encoding='utf-8'):
        with progress.open('a',encoding='utf-8') as f: f.write(section)
    print('summary and progress updated')


def feature_comparison():
    """Rebuild the feature_comparison report from saved experiment outputs."""
    import json
    import pandas as pd
    from severity_feature_comparison import OUT, ROOT
    
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['protected_hashes_unchanged'] and not verification['test_rows_loaded']
    scores=pd.read_csv(OUT/'scores.csv')
    overall=pd.read_csv(OUT/'overall_scores.csv')
    deltas=pd.read_csv(OUT/'feature_deltas.csv')
    intervals=json.loads((OUT/'paired_week_intervals.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    inventory=pd.read_csv(OUT/'experiment_inventory.csv')
    columns=['fold','method','n','log_loss','brier','macro_f1','accuracy','class1_tp','class1_fp','class3_recall','class4_recall','class4_fp']
    lines=['等级预测：任务固定与同条件特征对照（2026-12-08）','',
        '本轮完成方案步骤1、2。主任务为来源未知条件下的历史事故报告等级预测，目标和输入输出见 Severity_Task_Scope.txt。',
        '预测目标为历史 Severity=1/2/3/4；不等同伤亡或真实物理影响。缺首次快照，不能声称已验证首次获知时预测。',
        '现有主力是LightGBM，上一轮方案中称CatBoost已纠正。网站手动场景不提供匿名Source选项。',
        '', '本轮主要判断：',
        '1. 天气在有/无设施两条路径、两个开发窗口均降低Log loss和Brier，但加入天气后的三级/四级召回可能下降，不能称各级全面改善。',
        '2. 已有天气时加入设施，两窗Macro-F1增加约0.0061—0.0066，三级召回增加约7.38—7.43个百分点；Log loss小幅降低，Brier反而略升。较早窗口Log loss周区间跨0，设施概率增量不能概括为稳定全面改善。',
        '3. D相对近期比例：2020Q4的Log loss更低、Brier更高；2021两项点估计均更差，其中Log loss差的周区间跨0。特征对照有增量不等于超过强简单基线。',
        '4. 两窗口所有A/B/C/D一级TP均0；2021四级召回约7.82%—10.52%。本轮没有修复稀有等级识别。',
        '5. D的Macro-F1在四组中两窗最高；B的Brier在四组中两窗最低。不能只按单项指标选最终版本；后续需冻结概率与逐类代价的选择规则。',
        '', '一、旧实验复用审查',inventory[['experiment','reuse_decision','limitation']].to_string(index=False),
        '', '完整明细和协议哈希：experiment_inventory.csv。旧设施对照、地理消融、校准、来源门控因样本、参数、窗口或输入不同，不合成统一排行榜。',
        '', '二、公平对照设计',
        'A=时间+地点(含Day/Night，13列)；B=A+天气及缺失标志(28列)；C=A+12设施(25列)；D=B+12设施(40列)。',
        '同一窗口四组使用完全相同训练/评价记录和标签。保留既有天气合格队列，A/C只是去掉天气输入，不能推断其对额外无天气样本的覆盖。',
        '训练起止时间均早于截止，移除与评价相连的疑似事件组；约0.001度位置、连续24小时间隔分组可能错合并/漏关联，不代表真实事件身份。',
        '2020Q4训练1726203/评价179942；2021训练1905582/评价670915。D和比例预测复用严格时序诊断缓存，A/B/C共补6次训练。',
        '全部固定LightGBM274轮、31叶、learning_rate=.05、min_child_samples=300、seed=20261205等原参数，无早停、权重、校准或阈值搜索。',
        '天气与类别词表仅训练期拟合，保留列的值不变。类别索引按子集重新映射。特征抽样=.9，故差值是固定学习流程的特征集增量，不是单独变量的因果效应。',
        '基线：训练多数类(硬预测，概率0按指标实现裁剪)、训练等级比例、训练截止前90天等级比例(各类0.5平滑)。分来源90天比例只作已知来源诊断。',
        '', '三、总体结果', overall[columns].round(6).to_string(index=False),
        '', 'Brier为四类平方误差之和的样本均值，越低越好；Log loss越低越好；Macro-F1不是准确率。多数类硬预测的Log loss高度依赖零概率裁剪，不用于概率版本选择。',
        '', '四、特征增量（candidate-reference，损失负值为改善）',deltas.round(6).to_string(index=False),
        '', '配对日历周块重采样95%区间（500次，开发数据描述，不是独立确认）：']
    for r in intervals:
        lines.append(f"{r['fold']} {r['candidate']}-{r['reference']}: Log loss {r['ll']}; Brier {r['br']}")
    lines += ['', '逐项解读：']
    for cand,ref,label in [('B','A','无设施时加入天气'),('D','C','已有设施时加入天气'),('C','A','无天气时加入设施'),('D','B','已有天气时加入设施')]:
        rows=deltas.loc[deltas.candidate.eq(cand)&deltas.reference.eq(ref)].set_index('fold')
        # D-C is present in intervals, add its exact point estimates directly.
        if len(rows)!=2:
            rows=pd.DataFrame([{ 'fold':fold, **{k:float(overall.loc[overall.fold.eq(fold)&overall.method.eq(cand),k].iloc[0]-overall.loc[overall.fold.eq(fold)&overall.method.eq(ref),k].iloc[0]) for k in ['log_loss','brier','macro_f1']}} for fold in ['2020Q4','2021']]).set_index('fold')
        lines.append(label+'：'+'；'.join(f"{fold} ΔLogloss={r.log_loss:+.6f}, ΔBrier={r.brier:+.6f}, ΔMacro-F1={r.macro_f1:+.6f}" for fold,r in rows.iterrows()))
    lines += ['', '五、逐类表现与来源变化']
    for fold in ['2020Q4','2021']:
        sub=overall.loc[overall.fold.eq(fold)&overall.method.isin(['A','B','C','D'])]
        lines.append(fold+'：')
        for k in [1,2,3,4]:
            lines.append(sub[['method',f'class{k}_n',f'class{k}_precision',f'class{k}_recall',f'class{k}_f1',f'class{k}_tp',f'class{k}_fn',f'class{k}_fp']].round(6).to_string(index=False))
    lines += ['分来源A-D结果（来源只是分组元数据）：',scores.loc[scores.scope.str.startswith('source:')&scores.method.isin(['A','B','C','D']),['fold','method','scope','n','log_loss','brier','macro_f1','class1_tp','class4_recall']].round(6).to_string(index=False),
        '完整逐月、逐来源结果见scores.csv；每种方法混淆矩阵另存。缺类分组的F1仍按四类等权并给缺类0分，AP缺类为空；小样本结果不能作为可靠验收。',
        '', '六、来源已知实验单列']
    source=pd.read_csv(ROOT/'Analysis/severity_source_probability/scores.csv')
    source=source.loc[source.scope.eq('all')&source.method.isin(['raw','global_bias','source_bias','source_prior'])]
    source.to_csv(OUT/'source_known_reference.csv',index=False)
    lines += [source[columns].round(6).to_string(index=False),
        '此表的fold2020Q4实际评价2020年12月，fold2021实际评价2021H2，样本66047/359700；不同于本轮完整Q4/2021，不能横向混排。',
        '来源偏置在较早修正段拟合，来源比例也用该段；与本轮最近90天训练来源比例不是同一基线。',
        '来源修正大幅改善总体损失，但四级召回下降；所有一级TP为0，Source3退化。匿名来源映射和线上可得性未确认，保留为诊断。',
        '', '七、核验与结论边界',
        '重建严格训练/评价队列；评价行ID/标签/疑似组ID逐条一致；原模型和缓存哈希保持；训练/评价编码抽查各50条一致；比例基线逐条一致；新模型保存重载及原始记录编码预测一致；所有概率有限且和为1。',
        'A/B/C/D完全不使用Source列；位置、天气等仍可能代理来源，去掉来源列不代表来源不变性。相同队列使特征比较公平，但天气质量筛选本身造成适用范围限制。',
        '2020Q4、2021均已反复用于开发，274轮曾在2020Q4选定；本轮只补固定预算对照，单种子结果不证明算法最优，也不是部署验收。',
        '保留2022/2023最终测试未读取或预测；本轮没有替换默认接口。下一步（方案步骤3）固定修正/门控/评价的独立时间段和选择规则，再考虑最终测试。',
        '', '复现与文件',
        'python -u severity_feature_comparison.py（完成后拒绝覆盖；仅允许同协议中断续跑）',
        'python -m severity_reports feature_comparison',
        'protocol.json:训练前协议与输入哈希；overall_scores.csv/scores.csv:完整指标；feature_deltas.csv:点估计增量；paired_week_intervals.json:区间；fit_times.csv:耗时；verification.json:核验。',
        'A/B/C研究包包含full_inputs、weather、columns、model；须先按完整编码器编码后选columns，其用途为本轮离线对照，不是已替换的SeverityRuntime服务包。D使用原severity_diagnostic12模型。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(overall[columns].round(6).to_string(index=False))


def separated_evaluation():
    """Rebuild the separated_evaluation report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix, log_loss
    from severity_separated_evaluation import OUT, CANDIDATES, BASELINES
    
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['selection_locked_before_evaluation_scoring'] and not verification['test_rows_loaded']
    outcomes=json.loads((OUT/'outcomes.json').read_text())
    cohorts=json.loads((OUT/'cohort_audit.json').read_text())
    parameters=json.loads((OUT/'calibration_parameters.json').read_text())
    intervals=json.loads((OUT/'paired_week_intervals.json').read_text())
    scores=pd.read_csv(OUT/'scores.csv')
    overall=scores.loc[scores.scope.eq('all')]
    cols=['fold','role','method','n','log_loss','brier','macro_f1','accuracy','class1_tp','class1_fp','class3_recall','class4_recall','class4_fp']
    # Replay saved evaluation arrays, independently checking reported metrics.
    for r in outcomes:
        fold=r['fold'];z=np.load(OUT/f'{fold}_evaluation.npz');y=z['true']
        for name in CANDIDATES+BASELINES:
            p=z[name];c=confusion_matrix(y,p.argmax(1)+1,labels=[1,2,3,4])
            row=overall.loc[overall.fold.eq(fold)&overall.role.eq('evaluation')&overall.method.eq(name)].iloc[0]
            assert c.sum()==row['n']
            np.testing.assert_allclose([log_loss(y,p,labels=[1,2,3,4]),np.trace(c)/c.sum()], [row.log_loss,row.accuracy],atol=1e-13)
            for j in range(4):
                assert c[j,j]==row[f'class{j+1}_tp']
                assert c[j].sum()-c[j,j]==row[f'class{j+1}_fn']
                assert c[:,j].sum()-c[j,j]==row[f'class{j+1}_fp']
            pd.DataFrame(c,index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{name}_confusion.csv')
    lines=['等级预测步骤3：分段修正、选模与后续开发评价（2026-12-08）','',
        '结论：本轮已完成训练/修正拟合/规则选择/后续评价分段，执行了训练前冻结的候选、保护和排序规则。',
        '本轮为来源未知主任务，B/D原版及全局温度缩放共4候选。推理不需要Source，分来源检查仅离线否决整个修正版。',
        '协议先于本轮拟合和评分写入；每窗选择快照先于该窗后续评价评分写入，评价后哈希不变。默认接口保留。',
        '这些时期此前已被反复查看，分段不能使旧数据重新成为独立确认。2022—2023最终测试未读取或预测。',
        '', '一、分段及排除记录']
    for c in cohorts:
        lines += [c['fold']+'：',json.dumps(c,ensure_ascii=False,indent=2)]
    lines += ['评价成员仅按开始时间，不使用真实持续时间筛选。跨段关联采用既有近似事件组，存在错合并/漏关联；结束时间仅代理标签已知，不证明首次报告可用。',
        '', '二、固定规则',
        '完整中文协议见根目录Severity_Evaluation_Plan.txt，机读协议见protocol.json。',
        '2020：模型训练<10月，10月拟合T，11月选择，12月评价；2021：模型训练<1月，上半年拟合T，Q3选择，Q4评价。',
        '温度候选必须保持自身原版逐条argmax，总体及n>=200来源的Logloss/Brier均不退化；小来源和稀有类标记不足。',
        '增量候选还必须在选择段对训练比例、训练前90天比例、修正段比例和修正段后90天比例的两种损失均不退化。',
        '排序按Logloss、Brier、特征数、原版优先、名称。无合格候选则明确increment_candidate=null，仅锁定研究参照。',
        '后续评价不改变选择；两窗均通过点估计与描述区间要求才允许继续确认增量。这是保守研究筛查，不是使用方商定业务阈值。',
        '本轮两窗都锁定B_raw为研究参照，均无增量候选通过全部基线筛查。B/D温度版本均因选择段Source2退化而未通过保护；即使后续评价总体概率指标更好，也不据此反向启用。',
        '', '三、温度参数',json.dumps(parameters,ensure_ascii=False,indent=2),
        '', '四、选择锁及原因']
    for r in outcomes:
        lock=json.loads((OUT/f"{r['fold']}_selection_lock.json").read_text())
        lines += [r['fold']+'：',json.dumps(r,ensure_ascii=False,indent=2)]
        for name,g in lock['gate_results'].items():
            failed=[s['source'] for s in g['source_checks'] if s['assessed'] and not s['passed']]
            insufficient=[s['source'] for s in g['source_checks'] if not s['assessed']]
            lines.append(f"{name}:自身保护={g['correction_pass']},基线筛查={g['baseline_pass']},来源退化={failed},未充分评估来源={insufficient}")
    lines += ['', '五、同一选择段与评价段总体结果（评价段不能用于重排选择）',overall[cols].round(6).to_string(index=False),
        '', '六、锁定参照后续评价的配对周块95%区间（candidate-reference）']
    for r in intervals:
        lines.append(f"{r['fold']} {r['candidate']} - {r['reference']}: LL={r['ll']}, Brier={r['br']}")
    lines += ['区间来自500次日历周块重采样；较早窗仅一个月，块数少。多组结果为开发描述，非独立显著性或上线验收。',
        '', '七、锁定研究参照的逐类表现']
    for r in outcomes:
        row=overall.loc[overall.fold.eq(r['fold'])&overall.role.eq('evaluation')&overall.method.eq(r['research_reference'])].iloc[0]
        lines.append(f"{r['fold']} {r['research_reference']}：")
        for k in range(1,5):
            lines.append(f"等级{k}: n={row[f'class{k}_n']}, precision={row[f'class{k}_precision']:.6f}, recall={row[f'class{k}_recall']:.6f}, F1={row[f'class{k}_f1']:.6f}, TP={row[f'class{k}_tp']}, FN={row[f'class{k}_fn']}, FP={row[f'class{k}_fp']}")
    lines += ['', '八、下一步边界',
        '每窗研究参照是按较早选择段锁定的流程输出，不自动成为最终网站模型；详见outcomes.json中的增量筛查与reference_only标记。',
        '若没有预选增量候选通过全部要求，应保留无稳定增量的结论。步骤4可决定保留哪个研究参照及展示方式，不因后续评价好看而更换本轮锁定选择。',
        '最终测试需在步骤4固定一套方案及哈希后再执行；不根据2022/2023结果重选或重校准。同一冻结方案分别报告两个年份及合并指标。',
        '稀有等级与来源适用性尚未验收，任何研究参照均research_only，概率不能直接称为可靠事故预警。',
        '', '九、核验与复现',json.dumps(verification,ensure_ascii=False,indent=2),
        '5项行为测试覆盖时间边界和组隔离、排序并列、无增量候选、来源局部退化、argmax变化拒绝。',
        '执行：python -u severity_separated_evaluation.py（完成目录拒绝覆盖）；python -m severity_reports separated_evaluation。',
        '角色清单不含等级；完整分来源/月指标见scores.csv；选择快照、输入/代码哈希、校准器及后续预测均已保存。',
        '独立重放16组后续预测：Logloss/准确率与逐类TP/FN/FP均与表格一致；16份混淆矩阵已导出。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(outcomes,ensure_ascii=False,indent=2))
    print(overall.loc[overall.role.eq('evaluation'),cols].round(6).to_string(index=False))


def runtime():
    """Rebuild the runtime report from saved experiment outputs."""
    import json
    from pathlib import Path
    import pandas as pd
    from severity_runtime import ROOT,WEATHER,LIMITS
    from severity_stage234 import FACILITIES
    OUT=ROOT/'Analysis/severity_runtime'
    
    r=pd.read_csv(OUT/'development_comparison.csv'); original=r.loc[r.model.eq('original_tuned')].set_index('source')
    rows=[]
    for _,row in r.loc[r.model.eq('runtime_frozen_region_v1')].iterrows():
        ref=original.loc[row.source]
        changes={m:row[m]-ref[m] for m in ['log_loss','brier','macro_f1','class3_recall','class4_recall']}
        # Conservative development screening, not user-agreed operational utility thresholds.
        tested=['log_loss','brier','macro_f1']+[f'class{k}_recall' for k in [3,4] if row[f'class{k}_n']>0]
        pass_metrics={m:changes[m]<=0 if m in ['log_loss','brier'] else changes[m]>=0 for m in tested}
        rows.append({'source':row.source,'n':int(row.n),'class1_n':int(row.class1_n),'class1_tp':int(row.class1_tp),
          **{'delta_'+k:v for k,v in changes.items()},'observed_no_regression_screen_passed':all(pass_metrics.values()),
          'regressed_metrics':','.join(k for k,v in pass_metrics.items() if not v),'operational_acceptance':'pending_target_source_and_independent_confirmation'})
    pd.DataFrame(rows).to_csv(OUT/'source_acceptance_screen.csv',index=False)
    policy={'scope':'conditional_on_reported_accident;historical2016to2021mixed_anonymous_sources','production_accepted':False,
       'source_name_mapping_verified':False,'target_platform_source':'not specified;manual scenario inputs are not a traffic report provider',
       'technical_gates':'frozen input handling, row-independent fill, raw/offline parity, error rejection and HTTP contract verified',
       'development_screen':'No observed regression in logloss/Brier/MacroF1 and supported grade3/4 recall vs original same cohort; conservative diagnostic only, not negotiated tolerance or statistical significance',
       'confirmation_gates':'Define target source/region/time and acceptable precision/recall/probability losses first; use untouched later data; document support for each grade; limited support cannot pass by absence of failures',
       'unsupported_claims':['injury/fatality prediction','accident occurrence probability','grade1 reliable discrimination','calibrated true-frequency guarantee','nationwide or new-provider generalization']}
    (OUT/'scope_policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    schema={'timestamps':['start_time','weather_timestamp'],'timezone':'IANA zone;ISO offsets accepted;naive ambiguous DST times rejected',
      'location':['start_lat','start_lng','state','county','city','zipcode'],'daylight':'sunrise_sunset=Day|Night',
      'weather_si':LIMITS,'weather_text':['weather_condition','wind_direction'],'facility_observed_integer_0_1':FACILITIES,
      'weather_window_minutes':[0,30],'max_missing_weather_fields':1,'max_records':100,'unknown_facility':'rejected',
      'median_reference':'training-only frozen county/state by month;no cross-request values','category_fallback':'Unknown and frozen model vocabulary pooling;unseen categories returned in response',
      'probability_classes':['1','2','3','4'],'probability_calibrated':False}
    (OUT/'input_contract.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    note='''统一离线/在线候选与本地研究服务（2026-12-07）

已完成：统一天气预处理、同一特征编码和274轮模型包、本地JSON CLI与HTTP入口、输入/错误校验、分来源开发筛查及版本追踪。没有发布公网或接入真实天气/地图/道路设施供应商。服务测试完成后已关闭，不在后台常驻。

为什么单独训练候选：原WeatherImputer.transform会借同一批其他观测，单条请求可能不同。runtime_frozen_region_v1只用训练拟合的地区月份中位数补单项数值缺失，类别缺失填Unknown；不借其他请求/当前批记录，保留训练原缺失标记。没有将新填补器无验证地装到原模型前面，而是同40字段词表、相同训练/验证ID、274轮配置重训一个独立候选。与原版的差异是天气填补策略（未知类别同样经原词表池化），非新增现场信息。

比较结果：完整2021验证原主力Macro-F1=0.350095/Log loss=0.429009；新候选0.349911/0.428362。1级TP均0，误报1003→993；新候选3级召回49.62%→49.38%、4级8.11%→8.02%。Source2/3的Log loss略升，均未通过保守的“观察值不退化”筛查；此筛查没有置信区间或业务容差，不等于完成正式验收。沿用既有跨截止回流训练约定和已反复查看的2021验证，属于回顾开发比较，不能称严格历史部署评估。详见development_comparison.csv、source_acceptance_screen.csv。

范围与决策：当前是历史混合报告来源、以发生事故为前提的交通影响预测。Source1/2/3品牌映射未证实，不能称为Bing或MapQuest专用模型，也不能把网站手动输入视为某个Source。原severity_probability.py及默认模型不替换；本候选独立提供。当前不采用全局校准，因为此前Source2/3退化。输出probability_calibrated=false、status=research_only及来源验收未通过标志。

运行（项目根目录）：
python severity_runtime.py --input Analysis/severity_runtime/request_example.json --output prediction_new.json
python severity_local_service.py --port 8765
GET http://127.0.0.1:8765/health
POST http://127.0.0.1:8765/predict  Content-Type:application/json
请求体为request_example.json的{"records":[...]}，输出示例response_example.json。HTTP只绑定本机127.0.0.1；Ctrl+C关闭。Python直接调用：SeverityRuntime().predict(records)。

输入契约：input_contract.json。气温摄氏、气压hPa、能见度km、风速km/h、湿度百分数。需要地点/州县城市/五位或ZIP+4邮编、IANA时区、昼夜、12个已知设施0/1及七项天气值。天气时间必须在事故前0—30分钟，最多一个天气字段null；设施null不默认为0。UTC或带偏移时间转换到指定当地时区，日光节约时间含糊的无偏移时间拒绝。区域/月份查不到数值统计时回退训练全局中位数；未知文字类别回退词表池化并返回提示，不代表通过覆盖验收。
州代码仅作格式检查；未进行地理编码、经纬度与州县/时区的一致性核验；数字坐标边界检查不是全国有效覆盖证明。调用方仍须从可靠位置服务获得正确地点、时区、设施和天气。拒绝未知设施的当前接口不能保证任意用户地点均可预测。

验收路径：先明确接入平台的实际字段供应商、目标地区与时期；预设每来源/等级可接受的概率损失和召回取舍，再用未用于选择的后续数据确认。当前开发对比不使用最终测试；缺少明确适用范围和预设条件时不提前消耗最终测试集。

验证：30条真实准备记录离线缓存→新天气处理→原始JSON接口一致；单条/批量/排列/单项缺失填补一致；UTC/本地时间等价；字段缺失、未来天气、越界数值与未知设施拒绝；标签/结束时刻/来源等无关输入不影响结果；CLI和HTTP健康/预测/400检查通过。温度版校准未接入。原始构建代码快照与运行时诊断包装修正的哈希说明保留protocol.json中。
'''
    (OUT/'README.txt').write_text(note,encoding='utf-8')
    progress=ROOT/'进度记录.md'
    section='''

## 2026-12-07 统一预处理、分来源开发验收与本地预测服务

按用户授权继续平台路径。发现原天气transform依赖当前批其他观测，建立单独候选runtime_frozen_region_v1：只用训练期冻结的地区/月份统计填补最多一个天气缺失，类别填Unknown，不借当前批或其他请求。保留原40字段词表、全部1907547训练与669802验证ID、主力274轮配置；新策略重训，不将旧模型和新预处理强行拼接。项目真实天气/地图/设施供应商尚未接入，来源适用范围仍为混合匿名历史报告，未自行指认Source品牌。

模型包Analysis/severity_runtime/runtime.joblib包含冻结天气统计、输入编码与模型；入口severity_runtime.py（JSON CLI/Python）、severity_local_service.py（仅127.0.0.1的HTTP研究接口）。输入单位、IANA时间、天气先后、七项天气最多一项缺失、真实设施0/1、邮编等校验已实现，返回四级概率、未知类别/填补信息和research_only/未校准/来源未验收标志。实际位置与行政区/时区核验及动态天气获取仍需外部适配器，数字范围检查不是覆盖证明。

验证完整2021：原主力Macro-F1 0.350095、Log loss0.429009，新候选0.349911、0.428362；1级正确仍0，误报1003→993；3/4级召回略降。按相同验证来源比较，Source2/3概率损失略升。source_acceptance_screen.csv采用保守“不观察到相对原版退化”的开发筛查，非用户商定业务阈值或统计显著性验收；全部来源正式接入仍待明确目标与独立确认。不替换原severity_probability.py默认模型，不在新候选上沿用之前已观察退化的全局校准器，测试集未使用。

30条真实记录离线/在线概率一致，批次排列及单条/批量/单项缺失处理一致，UTC时间等价，9种无效输入被拒绝；CLI与实际本地HTTP健康/预测/400检查通过，测试服务已关闭。本地socket在默认沙箱受限，经自动批准的本机访问提权完成核验。修复了SubsetInputs包装下读取词表的诊断属性访问，模型与填补转换未变；构建快照及修正哈希独立记录。成果README.txt、request_example.json/response_example.json、input_contract.json、scope_policy.json、development_comparison.csv、source_acceptance_screen.csv、verification.json及协议。
'''
    if '## 2026-12-07 统一预处理、分来源开发验收与本地预测服务' not in progress.read_text(encoding='utf-8'):
        with progress.open('a',encoding='utf-8') as out: out.write(section)
    print('Documentation and source screens ready')


def source_audit():
    """Rebuild the source_audit report from saved experiment outputs."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import joblib
    from severity_stage234 import sha256
    ROOT=ROOT_DIRECTORY
    OUT=ROOT/'Analysis/severity_source_audit'
    
    a=json.loads((OUT/'audit_verification.json').read_text())
    fuzzy=json.loads((OUT/'fuzzy_summary.json').read_text())
    chain=pd.read_csv(OUT/'chain_by_source_severity.csv')
    for n,d in [('clean','raw'),('weather_0_30','clean'),('task_expected','weather_0_30')]: chain[n+'_retention_pct']=100*chain[n]/chain[d]
    chain.to_csv(OUT/'chain_retention_summary.csv',index=False)
    month=pd.read_csv(OUT/'chain_by_month_source_severity.csv')
    rates=[]
    for stage in ['raw','clean','weather_0_30','task_expected']:
        table=month.pivot_table(index=['month','source'],columns='severity',values=stage,aggfunc='sum',fill_value=0)
        table['total']=table.sum(axis=1); table['class1_pct']=table.get(1,0)/table.total*100
        rates.append(table.reset_index().assign(stage=stage))
    pd.concat(rates).to_csv(OUT/'monthly_class1_rates.csv',index=False)
    r=pd.read_csv(OUT/'source_control_results.csv'); r['class1_ap_lift']=r.class1_ap/r.class1_prevalence.replace(0,np.nan)
    r.to_csv(OUT/'source_control_results_with_lift.csv',index=False)
    changes=[]
    for _,row in r.loc[r.train_source.ne('mixed')].iterrows():
        base=r.loc[r.fold.eq(row['fold']) & r.train_source.eq('mixed') & r.validation_source.eq(row.validation_source)].iloc[0]
        item={'fold':row['fold'],'train_source':row.train_source,'validation_source':row.validation_source,'class1_n':row.class1_n}
        for m in ['macro_f1','log_loss','class1_tp','class1_fp','class1_ap','class3_recall','class4_recall']: item['delta_'+m]=row[m]-base[m]
        changes.append(item)
    pd.DataFrame(changes).to_csv(OUT/'source_control_deltas.csv',index=False)
    duplicates=pd.read_csv(OUT/'exact_duplicate_label_matrix.csv')
    matrices=duplicates.groupby(['severity','survivor_severity']).n.sum().unstack(fill_value=0)
    matrices.to_csv(OUT/'removed_to_survivor_matrix.csv')
    lines=['来源与清洗链路审计（2026-12-07）','', '一、边界与结论解释',
      '诊断标签限定开始时间至2021；2022/2023仅参与原始/清洗全表总行数计数，不作分级分析、选模或预测。',
      'Source1/2/3提供商映射仍未核实。跨来源等级差异不是错标证明；空间时间相近不是同事件证明。',
      '所有原始标签、清洗数据和已有基线保持原文件。新模型不登记为正式基线。','',
      '二、逐条审计核验',json.dumps(a,ensure_ascii=False,indent=2),'',
      '来源×等级链路统计及阶段保留率：',chain.to_string(index=False),'',
      '精确事件键被删除记录的原标签→首条保留标签矩阵：',matrices.to_string(),'',
      '这是同秒、六位小数坐标事件键内的不同报告，不等同人工确认的同一事故；清洗按输入顺序保留首条，可能形成标签选择偏差。',
      '辅助抽查82对冲突上下文（exact_conflict_review_pairs.csv及exact_conflict_context.csv）：Source1有同时间位置2/4级记录，文本分别为Accident/Open与Road closed，结束时间亦不同。例如A-3456869与A-3456867、A-3463099与A-3463085。支持存在事件状态或报告版本差异的可能，不证明标签随机错误；CSV顺序不能当作更新时间。',
      '23875条分歧涉及21441个不同保留ID，其中23498条来自Source1、364条Source2、13条Source3；涉及任一端为1级的仅37条。因此去重的2/4级分歧重要，但不能单独解释1级失效。',
      '逐条已校验保留记录Severity未改变、所有历史删除记录能在清洗表找到精确键保留项；天气窗口和缺失过滤预期成员与原行级trace一致。','',
      '三、标签一致性候选与人工工作',json.dumps(fuzzy,ensure_ascii=False,indent=2),
      'blind_review_A.csv、blind_review_B.csv为两位审核者独立填写；review_key.csv仅由组织者保管。随机化采用ID哈希优先级的分层抽样，非总体比例样本。',
      '先判断证据是否足够，再给等级或等级范围；允许无法判断。原Description可能包含后续更新，只作历史审计，不作初始预测输入。',
      '首轮隐藏原等级和Source，降低锚定；完成后揭示来源检查口径。没有统一标注规则时不强制四级重标。',
      'fuzzy_class1_candidates.csv需结合fuzzy_candidate_context.csv检查同道路、方向与文本，确认前不能计算为真实标签冲突率。',
      '人工未填写前，不计算虚构一致率或Kappa，不将模型分歧当作错标。','',
      '四、固定配置来源对照',
      '两个窗口：既有内部2020Q4严格截止窗口，以及既有2021回顾验证。每窗固定原40字段200轮LightGBM、同一种子、不加权、不调参。',
      '分别训练混合、Source1、Source2、Source3、去Source1。2021混合参照直接重用原设施基线；其余9个新拟合。',
      '每窗保持相同冻结的词表/天气处理以隔离训练样本来源构成；词表和天气统计使用整个训练窗口，因此并非完全独立的单来源端到端系统。',
      '内部与完整窗口天气处理模式不同、完整数据保留跨边界归训练约定；跨窗结果不解释为纯时间因果效应。',
      '固定四级Macro-F1含零支持类别；必须同时看每个验证来源的样本数、1级数量及AP相对占比的lift。',
      r[['fold','train_source','validation_source','train_n','train_class1','class1_n','macro_f1','log_loss','class1_tp','class1_fp','class1_ap','class1_ap_lift','class3_recall','class4_recall']].to_string(index=False),'',
      '收益/损失：source_control_deltas.csv的差值均针对相同时间窗口与相同验证来源的mixed，不比较各模型各自来源上的原始分数。',
      '分来源同时改变样本量、地域覆盖、类别比例，结果只是来源训练构成敏感性，不足以单独证明标签噪声因果；未做等样本量匹配或多种子显著性检验。','',
      '五、后续判断原则',
      '若来源内仍弱且AP接近占比：继续核查信息不足与等级边界；若来源内明显改善而跨来源失败：重点补目标来源数据及核对映射。',
      '若去重删除大量相冲突报告：先保留事件组和多份原标签供核查，未来采用事件分组切分，避免直接以多数票或模型预测改标签。缺少lastModified/首次报告快照时，无法确定初始、峰值或最终等级，应明确现目标是保留报告等级。',
      '三分类/分层是后续独立方案；需先将原四分类预测映射到相同目标作公平比较。当前不合并标签。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    checks={'audit_code_matches_protocol':historical_sha256(ROOT/'severity_source_audit.py')==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
      'original_facility_model_sha256':historical_sha256(ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib'),
      'original_base_model_sha256':historical_sha256(ROOT/'Analysis/severity_class1/lightgbm_full_none.joblib'),
      'control_metric_rows':len(r),'human_review_pending':True}
    assert checks['audit_code_matches_protocol']
    assert checks['original_facility_model_sha256']=='562241838f5d41babf69c8be1989c43d4460b1a05cf8cb07f2dd5868659ddd92'
    assert checks['original_base_model_sha256']=='7e751796ede969d5dbf11864ae249c48af621288e40138fe7302ffbb2002eb04'
    for path in OUT.glob('*_validation.npz'):
        v=np.load(path); p=v['probabilities']; assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        fold=path.name.split('_')[0]
        bundle=OUT/(path.name.removesuffix('_validation.npz')+'.joblib')
        if bundle.exists():
            pack=joblib.load(bundle)
            cache=ROOT/('Analysis/severity_priority123/inner_val_features.npy' if fold=='2020Q4' else 'Analysis/severity_facilities/val_features.npy')
            x=np.load(cache,mmap_mode='r'); ix=np.linspace(0,len(p)-1,20,dtype=int)
            pp=pack['model'].predict_proba(pd.DataFrame(x[ix],columns=pack['inputs'].columns))
            aligned=np.zeros((len(ix),4)); aligned[:,pack['model'].classes_.astype(int)-1]=pp
            assert np.allclose(aligned,p[ix],atol=1e-12)
            del pack,x
    checks['reloaded_model_cached_feature_parity']='20 validation rows per new model; preprocessing inherited from previously verified cache'
    (OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REPORT READY',flush=True)


def source_probability():
    """Rebuild the source_probability report from saved experiment outputs."""
    import json
    import pandas as pd
    from severity_source_probability import OUT,ROOT
    def table(df):
        rows=[df.columns.tolist(),['---']*len(df.columns),*df.itertuples(index=False,name=None)]
        return '\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows)
    
    verify=json.loads((OUT/'verification.json').read_text())
    assert verify['protected_hashes_unchanged'] and verify['no_test_loaded'] and verify['code_hash_matches']
    assert all(all(c[k] for k in ['group_and_row_disjoint','reload_batch_and_unknown_source_fallback','finite_normalized']) for c in verify['checks'])
    s=pd.read_csv(OUT/'scores.csv'); allrows=s.loc[s.scope.eq('all')]
    fields=['fold','method','n','log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']
    deltas=[]; screens=[]
    for (fold,scope),g in s.groupby(['fold','scope']):
        ref=g.loc[g.method.eq('raw')].iloc[0]
        for _,r in g.loc[~g.method.eq('raw')].iterrows():
            d={k:r[k]-ref[k] for k in ['log_loss','brier','macro_f1','class1_ap','class3_recall','class4_recall']}
            deltas.append({'fold':fold,'scope':scope,'method':r.method,**d})
    for (fold,method),g in s.loc[s.method.ne('raw')].groupby(['fold','method']):
        checks={}
        for _,r in g.loc[g.scope.isin(['all','source1','source2','source3'])].iterrows():
            ref=s.loc[s.fold.eq(fold)&s.method.eq('raw')&s.scope.eq(r.scope)].iloc[0]
            checks[r.scope]=bool(r.log_loss<=ref.log_loss and r.brier<=ref.brier and r.macro_f1>=ref.macro_f1 and (ref.class3_n==0 or r.class3_recall>=ref.class3_recall) and (ref.class4_n==0 or r.class4_recall>=ref.class4_recall))
        screens.append({'fold':fold,'method':method,'all_scopes_no_observed_regression':all(checks.values()),**checks})
    pd.DataFrame(deltas).to_csv(OUT/'deltas_vs_raw.csv',index=False)
    pd.DataFrame(screens).to_csv(OUT/'development_screen.csv',index=False)
    puzzles=[
      {'puzzle':'来源修正提升是否来自可迁移事故信息？','evidence':'2021H2总体Logloss0.398143→0.211376，Source1约占70%；Source2也0.490911→0.466337，但Source3退化0.326949→0.360848。','interpretation':'既有来源构成收益，也有Source2条件概率收益；不能把整体改善归为更准确的统一物理事故等级。','next':'先确定平台真实供应商与等级口径；按目标来源独立确认。'},
      {'puzzle':'为何概率指标改善，四级却几乎不再被选中？','evidence':'来源修正四级正确327→8，召回5.56%→0.136%；平均P4由2.95%降至0.952%，真实1.636%；P4 AP也0.0892→0.0741。','interpretation':'当前均值概率修正压低少数类，概率损失与最大概率决策目标有冲突，且不只是阈值变化，排序也退化。','next':'有明确代价/警报预算后独立拟合决策规则；概率修正需加分来源与四级保护约束，不直接推广。'},
      {'puzzle':'一级AP略升是否表示一级已可识别？','evidence':'2021H2来源修正AP lift约1.42，Source2内仅1.04；所有方法一级TP均0，修正后一级前1000名仍0命中，前5000名1条。','interpretation':'部分AP改善可能只是来源排序；44条真一级不足以稳定确认；纯来源比例的AP较高也没有来源内个体排序。','next':'补目标来源近期一级/二级及可复现规则，不能仅凭总体AP挑选版本。'},
      {'puzzle':'如果线上不知道Source，来源条件修正还能用吗？','evidence':'程序对未知来源回退全局偏置，但全局偏置H2三级召回42.46%→6.22%，四级5.56%→0.34%。','interpretation':'代码可回退不代表业务可接受；手动场景不能自然映射为匿名Source。','next':'来源未知的路径继续保留原版研究输出；不得从原标签或预测推断来源。'},
      {'puzzle':'来源偏差、时期变化和标签定义变化如何区分？','evidence':'训练一级集中Source1且多数在2020年；同来源县月匹配仍失效；历史报告缺首次快照和可靠更新时间链。','interpretation':'当前对照支持迁移问题，但不能唯一确定成因，也不能据此批量改标。','next':'需要供应商版本说明、首次报告快照、明确的等级时间目标；最终测试只能确认冻结方案表现，不能补足标签语义。'}]
    (OUT/'puzzles.json').write_text(json.dumps(puzzles,ensure_ascii=False,indent=2),encoding='utf-8')
    cohort=json.loads((OUT/'cohorts.json').read_text(encoding='utf-8')); readiness=json.loads((OUT/'data_readiness.json').read_text(encoding='utf-8'))
    report='''来源条件概率修正与固定混合实验（2026-12-07）

已完成三步：
1. 在严格时间/事件候选组隔离模型上，比较全局类别偏置与向全局收缩的来源类别偏置。
2. 比较修正段来源比例及固定25%/50%比例混合，拆分总体、来源、月份和等级的收益/代价。
3. 完成平台目标、真实来源、初始快照、现场字段及在线适配的数据准备度清单，明确puzzle与下一步证据。

协议：较早2020年10—11月拟合→12月评估；2021上半年拟合→下半年评估。修正记录end早于评估起点，并剔除出现在评估中的候选事件组。上游模型、天气、词表均冻结。新修正只读严格模型的开发预测；不接触最终测试。
来源偏置每来源3个零和自由参数，L2=0.01，样本至少200；以n/(n+5000)向全局偏置收缩。来源比例以5000个全局伪样本收缩；混合权重固定0.25/0.50，未搜索或据后续效果选权重。2020修正段Source3仅21条，使用全局偏置回退。未知来源同样回退全局，但无上线验收。
'''+json.dumps(cohort,ensure_ascii=False,indent=2)+'\n\n相同评估人群比较（本轮H2/Dec，不能与旧全年度分数直接比较）：\n'+allrows[fields].to_string(index=False)+'''

主要收益：来源收缩修正两窗总体Logloss/Brier/Macro-F1均改善；2021H2三级召回42.46%→50.34%。相较修正段来源比例，来源偏置仍提供额外概率信息（2021H2 Logloss0.275160→0.211376）。
主要代价：2021H2四级召回5.56%→0.136%（327→8），较早窗口8.94%→0；Source3概率和决策退化。所有一级TP仍0。固定25%混合虽改善总体概率损失，但三级/四级召回均下降；50%代价更大。没有版本通过本轮保守开发筛查。
筛查要求总体及有支持的各来源Logloss/Brier/Macro-F1、三级四级召回均不观察到退化，见development_screen.csv。该筛查仅用于暴露权衡，不等同约定业务容差、独立统计检验或上线标准。

一级AP与TopK：见scores.csv、class1_topk.csv。来源内AP应相对该来源占比比较；来源比例在来源内给出相同分数，其TopK受并列顺序影响，不能解释为个体识别能力或宣称高排名稳定。来源偏置的多类归一可能改变某一级的排序，不能当作只移动阈值。

不确定性：两个后续时期此前均被开发查看。按周配对500次重采样区间只描述当前数据，不是独立确认；四级/一级、Source3支持少时尤其不稳定。没有根据本次效果反向搜正则、收缩强度或混合权重。所有结果不能确立来源差异的因果解释或错标比例。

待解问题与建议证据：
'''
    for p in puzzles: report+='\n'+p['puzzle']+'\n证据：'+p['evidence']+'\n解释：'+p['interpretation']+'\n下一步：'+p['next']+'\n'
    report+='\n数据/平台准备度：\n'+json.dumps(readiness,ensure_ascii=False,indent=2)+'''

结论：暂不替换默认概率API与runtime，不把新增来源条件模型描述成已经解决一级问题。首先固定平台目标和来源可用性；后续可在训练/修正段设计保留四级能力的受约束概率/决策方案，然后在独立数据验证。需要新增供应商或现场信息时，先有字段可用时间证据。
验证：训练模型哈希保持；修正/评估base_row与候选事件组互斥；概率有限归一；修正器保存重载、单条/批量一致、未知来源回退一致通过；没有启动服务或改原数据。
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    progress=ROOT/'进度记录.md'; text=progress.read_text(encoding='utf-8'); heading='## 2026-12-07 来源条件概率修正、混合对照与平台数据准备度'
    if heading not in text:
        entry='\n\n'+heading+'\n\n完成severity_source_probability.py及汇总，详见Analysis/severity_source_probability/report.txt、protocol.json、scores.csv、deltas_vs_raw.csv、development_screen.csv、puzzles.json、data_readiness.json与配对周区间。先写入启动复盘后再实验。\n\n'+table(allrows[fields])+'\n\n来源修正L2=.01，收缩n/(n+5000)，来源至少200，比例伪样本5000；混合25%/50%固定不搜索。严格模型冻结；2020Oct-Nov修正→Dec，2021H1修正→H2，end早于评估截止且移除跨段候选事件组。\n\n来源偏置两窗总体概率与Macro-F1改善，但2021H2四级正确327→8、Source3退化；所有一级TP0。混合也牺牲三级四级召回。没有版本通过保守不观察到退化筛查，不替换默认模型。Source身份未核实、平台来源可用性与标签时点待明确；未知来源代码回退不代表业务接受。一级AP部分改善可能来自来源排序，来源内提升微弱，比例TopK有并列顺序影响。\n\n'
        for p in puzzles: entry+='- Puzzle：'+p['puzzle']+' '+p['evidence']+' 下一步：'+p['next']+'\n'
        entry+='\n两个后续时期仍是已查看开发数据；保护哈希、概率归一、修正/评估行与候选组隔离、保存重载/批次一致和未知来源回退验证通过。最终测试未读，服务未启动。\n'
        progress.write_text(text+entry,encoding='utf-8')
    print('Report, progress, tradeoffs and puzzles saved')
    print(pd.DataFrame(screens).to_string(index=False))


def protected_decision():
    """Rebuild the protected_decision report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from severity_protected_decision import OUT,ROOT,REF
    def table(df):
        rows=[df.columns.tolist(),['---']*len(df.columns),*df.itertuples(index=False,name=None)]
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
    
    p=pd.read_csv(OUT/'probability_scores.csv'); d=pd.read_csv(OUT/'decision_scores.csv'); alerts=pd.read_csv(OUT/'grade4_alerts.csv')
    gp=pd.read_csv(OUT/'gated/probability_scores.csv'); gd=pd.read_csv(OUT/'gated/decision_scores.csv')
    gates=pd.read_csv(OUT/'gated/calibration_gates.csv')
    full=pd.concat([d,gd],ignore_index=True); overall=full.loc[full.scope.eq('all')]
    prob=pd.concat([p,gp],ignore_index=True)
    v=json.loads((OUT/'verification.json').read_text()); vg=json.loads((OUT/'gated/verification.json').read_text())
    assert v['protected_hashes_unchanged'] and v['no_test_used'] and v['code_hash_matches'] and vg['code_hash_matches'] and not vg['test_used']
    assert all(c['P4_and_grade4_flags_identical'] for c in vg['checks'])
    diffs=[]; uncertainty=[]
    for fold in ['2020Q4','2021']:
        a=overall.loc[overall.fold.eq(fold)&overall.rule.eq('raw_argmax')].iloc[0]
        for _,b in overall.loc[overall.fold.eq(fold)&overall.rule.ne('raw_argmax')].iterrows():
            diffs.append({'fold':fold,'rule':b.rule,**{c:b[c]-a[c] for c in ['accuracy','macro_f1','class1_recall','class2_recall','class3_recall','class4_recall','class4_fp']}})
        z=np.load(OUT/f'{fold}_evaluation.npz'); g=np.load(OUT/f'gated/{fold}_evaluation.npz'); assert np.array_equal(z['base_row'],g['base_row'])
        meta=pd.read_csv(ROOT/f'Analysis/severity_source_probability/{fold}_evaluation_rows.csv.gz',parse_dates=['start_time'])
        assert np.array_equal(g['base_row'],meta.base_row)
        y=g['true']; new=g['decision_grade']; old=z['raw_grade']
        data=pd.DataFrame({'week':meta.start_time.dt.to_period('W').astype(str),'acc':(new==y).astype(int)-(old==y).astype(int),'rec3':((new==3)&(y==3)).astype(int)-((old==3)&(y==3)).astype(int),'n':1,'n3':(y==3).astype(int)}).groupby('week').sum()
        rng=np.random.default_rng(20261205); ix=rng.integers(len(data),size=(500,len(data)))
        uncertainty.append({'fold':fold,'comparison':'gated decision minus raw','accuracy_interval':np.quantile(data.acc.to_numpy()[ix].sum(axis=1)/data.n.to_numpy()[ix].sum(axis=1),[.025,.975]).tolist(),
             'recall3_interval':np.quantile(data.rec3.to_numpy()[ix].sum(axis=1)/data.n3.to_numpy()[ix].sum(axis=1),[.025,.975]).tolist(),'decision_differs_from_probability_argmax':int((new!=(g['probability'].argmax(axis=1)+1)).sum())})
    pd.DataFrame(diffs).to_csv(OUT/'decision_deltas.csv',index=False)
    (OUT/'decision_week_intervals.json').write_text(json.dumps(uncertainty,indent=2),encoding='utf-8')
    fields=['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']
    explanation='''准确度解释：
总体accuracy为全部样本预测正确比例；Macro-F1是四类F1的等权均值，不是样本正确比例，也不是概率校准准确率。2021H2原模型accuracy83.43%，此前完整来源偏置91.86%，本轮门控决策91.62%；Macro-F1分别0.3381、0.3901、0.4116。
H2二级占88.48%，全判二级accuracy88.48%，但一级/三级/四级召回全0，Macro-F1仅0.2347。因此accuracy高不能证明每级都好；原模型低于多数类accuracy说明其为识别其他等级付出误报代价，也提示目前决策效率不足。
本轮门控决策二级召回97.76%，三级召回50.99%、精确率74.87%；一级召回0、四级召回5.56%、精确率18.47%。四级仍漏掉约94.44%，预测四级仍有1443条误报；新的总体提升并未解决四级识别。
一级和四级F1较低会拉低等权Macro-F1；一级F1为0时，即使另外三类完美，四类Macro-F1上限也只有0.75。
成因证据：训练一级集中2020年Source1，未来一级来自其他Source；来源和时间分布变动明显。现40字段主要为环境背景，缺预测时可得的占道/通行影响。等级边界与标签时点未统一，不能将现有分歧直接当错标。训练/未来匹配排序落差支持过拟合/迁移风险，但不能确定各成因贡献。持续时间不作为输入。
'''
    report='''保留四级概率、显式分类决策及来源门控实验（2026-12-07）

一、实验与结果
冻结严格时序模型，在原较早修正段拟合，后续Dec2020/H2-2021评估。保持原P4逐条完全不变，只修正P(1/2/3 | 非4)。固定正则.01、来源收缩5000，无调参搜索。
若仍使用修正后概率的argmax，四级召回仍下降，因为其他等级概率上升后会超过P4。故单独测试显式decision_grade：保留原模型全部四级标志，其余按修正后的1—3级条件概率分类；probability与most_likely_grade保持各自定义，不把decision_grade伪称最大概率等级。
'''+overall[fields].to_string(index=False)+'\n\n概率质量（显式决策不会改变概率损失）：\n'+prob.loc[prob.scope.eq('all'),['fold','method','log_loss','brier','class1_ap','class4_ap']].to_string(index=False)+'''

相对原模型：2021H2门控后accuracy83.43%→91.62%（+8.19个百分点），Macro-F1 .3381→.4116，三级召回42.46%→50.99%，Logloss .398143→.209806。四级正确327、误报1443均原样保留，一级正确仍0。Source2二级召回有下降（94.22%→91.50%），对应三级召回提升；不能称所有等级都改善。
相对上轮来源偏置：accuracy91.86%→91.62%（-0.24个百分点），Macro-F1 .3901→.4116，四级正确8→327，误报29→1443。恢复四级以更多误报为代价，并非额外发现了事故信息。
较早窗口门控accuracy81.53%→81.72%、Macro-F1 .3364→.3431，远小于H2收益，效果明显依赖来源/时期构成。

二、来源门控
门控规则在计算前写入gated/protocol.json：仅用较早修正段检查来源n>=200、Logloss/Brier不高于原模型、Macro-F1与有支持三级召回不低于原模型；四级按结构保持。失败或未知来源回退原概率/原分类。门控和修正用同一段数据会有选择乐观偏差，未来应拆分拟合与门控段。
'''+gates.to_string(index=False)+'''
2021接受Source1/2，Source3退回原版；2020较早窗口Source1因少量三级召回条件失败而回退，只有Source2接受，展示保守门控会损失整体改善机会。200仅为研究最低支持，非业务批准的验收数。
门控在观察到之前来源退化后提出，两个后续时期均被反复查看，因此是开发修正，不是独立确认。不能宣称通过正式上线验收，也不能猜测匿名Source的真实供应商。

三、四级独立警报规则
每种分数只在修正段选择阈值，使负例误报数不超过原argmax四级误报数；评估段不反向调整阈值。警报与四分类decision_grade不同，不相互替换。
'''+alerts.loc[alerts.scope.eq('all')].to_string(index=False)+'''
H2原P4阈值警报正确350、误报1504，相对原argmax正确327、误报1443，多找23条并多误报61条；召回仍仅5.95%。来源修正P4在相同修正段预算下后续正确280、误报1480，未显示更好的四级警报排序。预算来自历史开发对照，不是已确定业务允许的误报率；未来误报预算不保证不漂移。

'''+explanation+'''

新的puzzle与下一步证据：
1. 保住原四级不等于提升四级，需补预测时的交通影响信息；单靠重分配1—3概率无法改变P4排序。
2. 来源2三级改善同时降低二级召回；应根据真实用途确定二级误报、四级漏报代价，不能只最大化总体accuracy。
3. 源内校准收益不等于统一物理等级更准确；Source身份/供应商与标签时点仍未明确，来源未知走原版研究路径。
4. 门控用修正集自身验收偏乐观、对稀有类别也不稳定；需要嵌套时间划分和独立后续数据，冻结候选后再用最终测试确认。
5. 一级仍TP0，不能通过保留/调整分类规则制造有效识别；目标来源近期一级、可复现1/2边界仍是重点。

验证与交付：原模型哈希不变、概率归一、P4与四级标志逐条相同、失败来源完整回退、修正段与评估候选事件组隔离、重载/单批一致通过。发现此前SourceProbability研究包保存为__main__入口类，修正了跨入口读取兼容，并保存为带模块名的独立副本；原包未覆盖，预测概率未改。新保护与门控包在独立Python入口重载验证。未修改默认API、未启动服务、未读取最终测试。
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    progress=ROOT/'进度记录.md'; text=progress.read_text(encoding='utf-8'); heading='## 2026-12-07 四级概率保护、显式决策与来源门控'
    if heading not in text:
        progress.write_text(text+'\n\n'+heading+'\n\n完成severity_protected_decision.py、severity_gated_decision.py与汇总。详见Analysis/severity_protected_decision/report.txt及各protocol/verification。\n\n'+table(overall[fields])+'\n\n'+explanation+'\n收益：门控H2 accuracy+8.19个百分点、Macro-F1+.0735、三级召回+8.54个百分点，四级标志保持原版；相对上轮来源偏置恢复四级正确8→327，但四级误报29→1443，总体accuracy下降约0.24个百分点。概率Logloss .398143→.209806。较早窗口门控accuracy仅+0.19个百分点，收益不稳定。\n\n明确probability/most_likely_grade与显式decision_grade不同。来源门控只用较早修正段，失败或未知来源回原版；同段拟合与门控存在乐观偏差，不算独立验收。四级警报阈值也只在修正段选，H2原P4警报比argmax多找23条、多误报61条，召回仍低。原P4保持不是增加识别信息；一级仍TP0。下一步须明确来源/时点和代价，并获得可用时点的现场数据；最终测试保留。\n\n验证逐条P4/四级决策保护、失败来源回退、概率和隔离通过。旧研究包__main__类的跨入口读取问题已通过兼容迁移保存独立副本；原模型包哈希保留。未替换默认API或启动服务。\n',encoding='utf-8')
    print('Report and progress updated')


def queue_replay():
    """Rebuild the queue_replay report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from severity_queue_replay import OUT, ROOT
    from severity_stage234 import sha256
    
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["arrival_aware"] and not verification["final_test_loaded"]
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert historical_sha256(ROOT / "severity_queue_replay.py") == protocol["code_sha256"]
    scores = pd.read_csv(OUT / "scores.csv")
    county = pd.read_csv(OUT / "county_scores.csv")
    changes = pd.read_csv(OUT / "paired_completion_changes.csv")
    deltas = []
    for (fold, minutes), group in county.groupby(["fold", "service_minutes"]):
        for comparator in ["fifo", "historical_time_place"]:
            left = group.loc[group.policy.eq("model_p4")]
            right = group.loc[group.policy.eq(comparator)]
            joined = left.merge(right, on=["state", "county", "timezone"], suffixes=("_model", "_reference"), validate="one_to_one")
            np.testing.assert_array_equal(joined.completed_model, joined.completed_reference)
            supported = joined.grade4_deadline_support_model.gt(0)
            difference = joined.grade4_within30_model - joined.grade4_within30_reference
            model = scores.loc[scores.fold.eq(fold) & scores.service_minutes.eq(minutes) & scores.policy.eq("model_p4")].iloc[0]
            reference = scores.loc[scores.fold.eq(fold) & scores.service_minutes.eq(minutes) & scores.policy.eq(comparator)].iloc[0]
            deltas.append(dict(fold=fold, service_minutes=int(minutes), comparator=comparator,
                total_counties=len(joined), grade4_supported_counties=int(supported.sum()),
                counties_more_timely_grade4=int((supported & difference.gt(0)).sum()),
                counties_fewer_timely_grade4=int((supported & difference.lt(0)).sum()),
                additional_grade4_within30=int(model.grade4_within30-reference.grade4_within30),
                recall30_difference=float(model.grade4_recall30-reference.grade4_recall30),
                restricted_mean_time_reduction=float(reference.grade4_restricted_mean_minutes-model.grade4_restricted_mean_minutes),
                extra_completed_grade4=int(model.verified_grade4-reference.verified_grade4)))
    pd.DataFrame(deltas).to_csv(OUT / "paired_policy_deltas.csv", index=False)
    columns = ["fold", "service_minutes", "policy", "completed", "verified_grade4",
               "grade4_per10", "grade4_deadline_support", "grade4_within30",
               "grade4_recall30", "grade4_restricted_mean_minutes"]
    text = [
        "交通事故报告核实队列回放",
        "",
        "任务是评估已有B模型四级评分，能否在相同人工核实能力下让历史四级报告更早完成核实。",
        "结果显示两个窗口均有小幅的30分钟期限内覆盖收益，且部分四级报告被推迟。预算和地区决定收益幅度，需同时审视提前和延后。",
        "使用已查看的2020年12月和2021年第四季度开发评价记录。开始时间近似接报时间，历史Severity=4作为目标代理。",
        "三种排序分别为到达顺序、过去合格记录的县/六小时时段四级比例、B原版P4。每次选择仅包含已到达且待核实的事件，相同评分按到达时间和记录ID排序。",
        "",
        "模拟条件",
        "每个州/县/时区组合设一个虚拟核实人员，单条服务分别耗时5、15、30分钟。服务一经开始就完成，不被新事件打断。人员空闲时立即取下一条。起始队列为空，窗口结束后停止计数。",
        "5/15/30分钟是分析假设，缺少真实核实时长、班次和可用警力。该值不能换算为推荐警员人数。",
        "历史基线仅使用较早修正段/选择段中结束早于评价起点的记录，取最近90天可用样本。2020只覆盖10—11月。县/六小时时段比例用100个虚拟观测向全局比例收缩，此数值在评分前固定。",
        "县界近似资源辖区，县内跨时区分开排队。当地时间转UTC比较，夏令时歧义/不存在时刻和缺辖区行排除，数量见cohort.json。",
        "",
        "总体结果",
        scores[columns].round(6).to_string(index=False),
        "",
        "单位与分母",
        "grade4_per10为每完成10次核实得到的历史四级报告数。grade4_within30为接报后30分钟内完成的四级数，分母仅包括窗口结束前至少30分钟到达的四级。",
        "grade4_restricted_mean_minutes是接报至核实完成耗时，包含正在服务的时间，每条最多记120分钟。尚未完成按120分钟计，仅使用窗口结束前至少120分钟到达的四级。",
        "service_minutes=30时，30分钟指标基本只计无需排队即可开始服务的记录，同刻批量到达仍可能因排序而变化。",
        "",
        "模型相对到达顺序及简单历史比例的配对差异",
        pd.DataFrame(deltas).round(6).to_string(index=False),
        "",
        "四级报告被提前或推迟的数量",
        changes.to_string(index=False),
        "earlier/later仅统计两种策略在窗口内都完成且时间严格提前/推迟的四级。rescued_before_end表示到达顺序未完成、排序后完成，displaced_past_end表示相反情形。",
        "",
        "决策含义",
    ]
    for fold in scores.fold.unique():
        for minutes in [5, 15, 30]:
            row = next(r for r in deltas if r["fold"]==fold and r["service_minutes"]==minutes and r["comparator"]=="fifo")
            text.append(f"{fold} 每条{minutes}分钟时，模型相比先到先核实，30分钟内四级核实数变化{row['additional_grade4_within30']:+d}，四级120分钟封顶平均耗时减少{row['restricted_mean_time_reduction']:.2f}分钟。")
    text += [
        "三种策略每县的完成总数相同。持续时间充裕时，各策略会处理大多数记录，完整时期的每10次四级发现数可能近似相等，模型收益主要体现为完成先后和期限内覆盖。",
        "更早核实一部分事件会让其他事件更晚，配对记录同时报告这两种变化。模型排序的适用性还取决于可接受的等待上限。",
        "",
        "解释和后续数据",
        "P4用于形成候选核实顺序，支持的解释是某些历史四级报告获得更早核实。要验证占道处置或警力需求，需补充首报快照、核实后的占道/车辆移动结果、接报/核实时间、人员可用状态和实际调度记录。",
        "天气合格筛选后的事故只是全部工作量的一部分。遗漏事件、窗口前积压和真实辖区边界可能改变拥挤程度。模型输入在历史开始时刻的实际可用性也缺少快照证据。",
        "核实后准确获知历史等级、固定服务时长均为模拟假设。本次没有反事实识别警力安排对事故后果的影响。收益仍需真实工作流数据确认。",
        "2021年每条15分钟情景，模型比到达顺序多及时核实85条，比历史时空比例多68条。四级120分钟封顶平均核实耗时为27.61分钟，到达顺序为29.70分钟。窗口内都完成的四级中268条提前、170条延后，另15条从窗口后提前到窗口内、11条反向推迟。",
        "同情景洛杉矶县30分钟内四级数由0/45增至13/45，迈阿密-戴德县由0/19增至10/19。圣迭戈县由7/10降至6/10。以上为开发回放的地区例子，样本量较小。",
        "回放不使用2022—2023保留测试，也没有按结果选定某个核实预算作为真实配置。窗口和模型均已参与此前开发，指标为描述性结果。",
        "",
        "复现",
        "python -m unittest test_severity_queue_replay.py",
        "python -u severity_queue_replay.py",
        "python -m severity_reports queue_replay",
        "完成输出拒绝覆盖。protocol.json包含评分前协议和缓存指纹，county_scores.csv可追溯每县结果，completion_records.csv.gz包含每条完成时间。",
        "已验证未来到达事件不能插队到已开始服务之前、同刻到达的确定性排序、固定核实能力与相同完成总数。"
    ]
    (OUT / "report.txt").write_text("\n".join(text), encoding="utf-8")
    print(scores[columns].round(4).to_string(index=False))
    print(pd.DataFrame(deltas).round(4).to_string(index=False))


def queue_choice_audit():
    """Rebuild the queue_choice_audit report from saved experiment outputs."""
    import json
    import joblib
    import numpy as np
    import pandas as pd
    from severity_queue_choice_audit import OUT, CACHE
    from severity_stage234 import ROOT, FACILITIES, sha256
    
    decisions = pd.read_csv(OUT / 'decisions.csv.gz', dtype={'fold': 'string'})
    intervals = []
    rng = np.random.default_rng(20261208)
    for (fold, minutes), frame in decisions.groupby(['fold', 'service_minutes']):
        for comparator in ['fifo', 'historical', 'random']:
            work = frame.assign(delta=frame.model_hit-frame[comparator+'_hit'], n=1)
            blocks = work.groupby(['state', 'county', 'timezone'])[['delta', 'n']].sum().to_numpy()
            sample = rng.integers(0, len(blocks), size=(1000, len(blocks)))
            totals = blocks[sample].sum(axis=1)
            low, high = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])
            intervals.append(dict(fold=fold, service_minutes=minutes, comparator=comparator,
                counties=len(blocks), hit_rate_difference=work.delta.mean(), low=low, high=high))
    pd.DataFrame(intervals).to_csv(OUT / 'county_block_intervals.csv', index=False)
    cases = pd.read_csv(OUT / 'case_candidates.csv')
    index = json.loads((CACHE / 'cache_index.json').read_text())
    raw = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index['2021']).set_index('base_row')
    raw = raw.loc[cases.base_row].copy()
    bundle = joblib.load(ROOT / 'Analysis/severity_feature_comparison/2021_B_model.joblib')
    encoder = bundle['full_inputs'].baseline
    prepared = bundle['weather'].transform(raw)
    x = pd.DataFrame(encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0))), columns=bundle['columns'])
    terms = np.asarray(bundle['model'].booster_.predict(x, pred_contrib=True)).reshape(len(x), 4, x.shape[1]+1)
    logits = terms.sum(axis=2)
    exp = np.exp(logits-logits.max(axis=1, keepdims=True))
    probabilities = exp/exp.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities, bundle['model'].predict_proba(x), atol=1e-12)
    np.testing.assert_allclose(probabilities[:, 3], cases.p4, atol=1e-12)
    full = []
    for i, row in cases.iterrows():
        for k in range(4):
            for feature, contribution in zip([*x.columns, 'base_logit'], terms[i, k]):
                full.append(dict(case=row['case'], base_row=int(row.base_row), grade=k+1,
                                 feature=feature, contribution=contribution))
    pd.DataFrame(full).to_csv(OUT / 'case_multiclass_contributions.csv', index=False)
    for k in range(4):
        cases['p'+str(k+1)] = probabilities[:, k]
    cases.to_csv(OUT / 'case_probabilities.csv', index=False)
    lines = ['同候选集选择审查补充解释', '',
        '15分钟情景的全部竞争时刻中，2020模型命中率1.6865%，随机期望1.7214%；2021模型1.6765%，随机期望1.7094%。',
        '2021年30分钟情景中模型2.0842%，随机期望1.6731%；2020同情景模型1.5319%，随机期望1.5962%。',
        '目前选择收益随窗口和虚拟服务时长变化，尚不足以确定稳定适用条件。', '',
        '按州/县/时区整体重采样1000次，保留同县内重复候选和时序依赖；跨县共同冲击未建模。',
        '以下区间仅描述已查看开发数据，对多情景比较未作校正，不代表新的独立验收。',
        pd.DataFrame(intervals).to_string(index=False), '',
        '成功例位于AL Tuscaloosa。2021-11-17，一条二级报告已等30分钟，一条四级报告已等6.78分钟。',
        '模型选中四级，两个P4约为0.33617%和0.33615%，差异极小。两条报告的P4/P2几乎相同。',
        '四类概率一起归一化，其他等级的评分变化也能改变P4。该例说明一次正确选择可以发生在近乎相同的评分之间。',
        '失败例位于AL Jefferson。2021-12-16 03:17，两条报告同时到达，实际分别为四级和二级。',
        '模型给二级报告P4约1.5848%，四级报告约1.5509%，从而优先选了二级。',
        '对模型选中的二级报告，四级相对二级的对数比贡献中，小时余弦约+0.689，县约+0.344，天气类型约-0.361，州约-0.391。',
        '这些值相对模型基准项解释单条预测。解释两条的差异需要逐项相减；失败例邮编差异贡献约-0.111，月份正弦约+0.078。',
        '树模型贡献取决于输入组合，相同时间或天气也可能因交互而分得不同贡献。',
        'case_multiclass_contributions.csv给出四类所有原始评分贡献。每类求和得z，P4=exp(z4)/sum(exp(z1)..exp(z4))，已逐条核验。',
        '候选案例按最小候选集和固定地区/时间顺序挑选，方便检查，不能用于估计总体成功率。', '',
        '下一步先在已有开发期检验近期训练与地区/来源分布变化是否解释失败，并记录首报输入缺口。',
        '若继续改模型，应先固定时间划分、候选与逐级指标，再执行比较。2022—2023已用于验收，后续重用应标明已查看。',
        '警力人数、车辆与处置装备的建议需要首报占道信息、真实核实耗时、在岗资源和实际调度结果。',
        '复现补充分析 python -m severity_reports queue_choice_audit。']
    (OUT / 'interpretation.txt').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'supplement_verification.json').write_text(json.dumps(dict(
        code_sha256=historical_sha256(Path(__file__)),
        additive_multiclass_probabilities_match=True,
        decisions_sha256=historical_sha256(OUT / 'decisions.csv.gz'),
        final_test_loaded=False), indent=2), encoding='utf-8')


def run(name):
    commands = {
        'stage234': stage234,
        'class1': class1,
        'priority123': priority123,
        'rolling': rolling,
        'diagnostic12': diagnostic12,
        'calibration': calibration,
        'feature_comparison': feature_comparison,
        'separated_evaluation': separated_evaluation,
        'runtime': runtime,
        'source_audit': source_audit,
        'source_probability': source_probability,
        'protected_decision': protected_decision,
        'queue_replay': queue_replay,
        'queue_choice_audit': queue_choice_audit,
    }
    if name not in commands:
        raise ValueError("Unknown report: "+name)
    commands[name]()
