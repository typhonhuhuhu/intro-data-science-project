import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from model_optimization.figures import font_setup
from .common import OUT, TABLES

TRACK={"model":"LightGBM","original_logistic":"旧逻辑回归","retrained_logistic":"重训逻辑回归",
       "FIFO":"先到先核实","LIFO":"后到先核实","score_age":"评分加等待权重",
       "area_history":"历史地区比例","area_time_history":"历史时空比例","state_history":"历史州比例",
       "random_expected":"随机期望","random_choice":"逐次均匀随机","random_fixed":"固定随机优先级",
       "history":"历史时空比例","logistic":"重训逻辑回归","ordinal_long":"有序长时二分类",
       "direct_long":"直接三分类长时列","logistic_long":"长时逻辑回归","all_long":"全部判长时",
       "frozen_spacetime":"冻结历史时空比例"}


def finish(fig,name):
    path=OUT/"figures"
    path.mkdir(exist_ok=True)
    fig.savefig(path/(name+".png"),dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plot():
    font_setup()
    def data(name):
        return pd.read_csv(TABLES/(name+".csv"))
    rank=data("ranking_budget")
    ordered=["model","area_history","area_time_history","FIFO","random_expected","original_logistic"]
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    fig.suptitle("固定核实预算下的四级覆盖")
    for (period,df),ax in zip(rank[rank.scope=="common"].groupby("period"),axes,strict=True):
        for name in ordered:
            row=df[df.policy==name]
            ax.plot(row.fraction,row.coverage,"o-",label=TRACK[name],ms=4)
        ax.set(title=f"{period} · 共同样本",xlabel="核实预算占候选报告比例",ylabel="四级覆盖率")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,"01_预算与四级覆盖")
    diff=data("ranking_intervals")
    diff=diff[(diff.scope=="common")&(diff.fraction==.10)&diff.reference.isin(ordered[1:])]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    fig.suptitle("10%共同预算下相对各基线的覆盖增量与95%周块区间")
    for (period,df),ax in zip(diff.groupby("period"),axes,strict=True):
        y=np.arange(len(df))
        ax.errorbar(df.point,y,xerr=[df.point-df.low,df.high-df.point],fmt="o",c="#295a89",capsize=3)
        ax.axvline(0,color="gray",linestyle=":")
        ax.set(title=period,yticks=y,yticklabels=df.reference.map(TRACK),xlabel="四级覆盖率增量")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    finish(fig,"02_固定预算相对增量")
    q=data("queue_outcomes")
    q=q[(q.scope=="full")&(q.grade==4)]
    main=q[(q.service_minutes==15)&(q.reviewers==1)]
    seeds=data("queue_main_seed_results")
    seeds=seeds[(seeds.scope=="full")&(seeds.grade==4)]
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    fig.suptitle("动态队列两种随机策略 · 各100次")
    for (period,sub),ax in zip(seeds.groupby("period"),axes,strict=True):
        rr=["random_choice","random_fixed"]
        ax.boxplot([sub[sub.policy==k].timely_30 for k in rr],tick_labels=[TRACK[k] for k in rr])
        for name,color in (("model","#295a89"),("FIFO","#8f512c"),("LIFO","#666666")):
            hit=main[(main.period==period)&(main.policy==name)].iloc[0].timely_30
            ax.axhline(hit,label=TRACK[name],color=color,ls="--",lw=1.3)
        ax.set(title=period,ylabel="30分钟内核实的四级报告数")
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,"03_动态随机策略")
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout="constrained")
    fig.suptitle("及时核实收益与等待代价 · 15分钟服务、每县1人")
    for (period,df),ax in zip(main.groupby("period"),axes,strict=True):
        x=np.arange(len(df))
        ax.bar(x-.2,df.timely_30/df.n,.4,label="四级30分钟内核实",color="#2d6896")
        ax.bar(x+.2,df.wait_over120,.4,label="四级超过120分钟",color="#df9d5b")
        ax.set(title=period,xticks=x,xticklabels=df.policy.map(TRACK),ylabel="四级报告比例")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(axis="x",labelrotation=25,labelsize=8)
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,"04_及时率与等待代价")
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    fig.suptitle("服务能力敏感性 · 模型比固定随机优先级多及时核实的四级报告")
    for (period,df),ax in zip(q.groupby("period"),axes,strict=True):
        subset=df.pivot(index="service_minutes",columns=["policy","reviewers"],values="timely_30")
        a=subset["model"]-subset["random_fixed"]
        norm=max(abs(a.values).max(),1)
        img=ax.imshow(a,cmap="RdBu",vmin=-norm,vmax=norm,aspect="auto")
        ax.set(title=period,xticks=np.arange(3),xticklabels=a.columns,yticks=np.arange(len(a)),yticklabels=a.index,
               xlabel="每县核实人员数",ylabel="单条服务时长（分钟）")
        for (i,j),v in np.ndenumerate(a.to_numpy()):
            ax.text(j,i,f"{v:+.0f}",ha="center",va="center",fontsize=9)
        fig.colorbar(img,ax=ax,shrink=.75,label="四级及时净增（条）")
    finish(fig,"05_服务能力敏感性")
    binary=data("long_baselines")
    use=["ordinal_long","direct_long","frozen_spacetime","logistic_long","all_long"]
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    fig.suptitle("长时二分类与同样本基线")
    for (period,df),ax in zip(binary[binary.method.isin(use)].groupby("period"),axes,strict=True):
        df=df.set_index("method").reindex(use)
        x=np.arange(len(df))
        for j,(metric,title) in enumerate((("ap","AP"),("f1","F1"),("top20_coverage","前20%覆盖"))):
            ax.bar(x+(j-1)*.23,df[metric],.23,label=title)
        ax.set(title=period,xticks=x,xticklabels=[TRACK[i] for i in df.index],ylabel="指标值",ylim=(0,.8))
        ax.tick_params(axis="x",rotation=23)
    axes[0].legend(frameon=False)
    finish(fig,"06_长时二分类基线对照")
    curves=data("long_pr")
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    fig.suptitle("长时识别的精确率—召回率及正类比例")
    for (period,df),ax in zip(curves.groupby("period"),axes,strict=True):
        for name in use[:-1]:
            part=df[df.method==name]
            ax.plot(part.recall,part.precision,label=TRACK[name])
        ax.axhline(df.prevalence.iloc[0],color="#666666",ls=":",label="真实长时比例")
        ax.set(title=period,xlabel="召回率",ylabel="精确率",xlim=(0,1),ylim=(0,1))
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,"07_长时精确率与召回率")
    acceptance=pd.read_csv(OUT/"acceptance_matrix.csv")
    fig,ax=plt.subplots(figsize=(12,6),layout="constrained")
    ax.axis("off")
    ax.set_title("网站功能与最终交付验收",fontweight="bold")
    cols=["任务","验收结果","交付等级","网站功能"]
    t=ax.table(cellText=acceptance[cols].values,colLabels=cols,colWidths=[.25,.15,.12,.48],cellLoc="left",colLoc="left",loc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1,1.6)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#d6dce3")
        cell.set_facecolor("#dce9f3" if r==0 else "#f3f6f9" if r%2==0 else "white")
    finish(fig,"08_网站功能与最终验收")
    calibration=data("long_calibration")
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    fig.suptitle("长时研究评分校准 · 仅绘制至少30条的十分位宽度分箱")
    for (period,df),ax in zip(calibration.groupby("period"),axes,strict=True):
        ax.plot([0,1],[0,1],":",color="#666666",label="理想校准")
        for name in use[:-1]:
            part=df[(df.method==name)&(df.n>=30)].sort_values("bin")
            ax.plot(part.mean_score,part.observed_fraction,"o-",ms=4,label=TRACK[name])
        ax.set(title=period,xlabel="分箱平均长时评分",ylabel="箱内真实长时比例",xlim=(0,1),ylim=(0,1))
    axes[0].legend(frameon=False,fontsize=8)
    finish(fig,"09_长时评分校准")
