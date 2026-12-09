"""Persist AI-assisted semantic review of 225 descriptions; not two human raters.

The explicit card assignments below were made after reading every description.
This creates analysis CSV artifacts, not an Excel workbook. No source/label key
is read; no model predictions or severity labels inform these assignments.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent/'Analysis/severity_source_audit'

# Evidence categories assigned after reading the full 225-card input.
GROUPS={
 'shoulder': [0,32,36,83,84,113,121,124,126,130,133,143,162,180,183,190,202],
 'lane': [21,24,25,26,27,31,32,34,53,63,65,78,85,88,96,97,105,107,111,112,115,116,117,121,127,128,129,134,135,137,139,140,145,155,163,164,169,178,198,202,206,209,211,224],
 'stationary': [2,14,19],
 'slow': [15,44,57],
 'expected_delay': [5,24],
 'delay': [115],
 'restriction': [8,58,147,159],
 'caution': [3,16,23,38,47],
 'lane_location': [6],
 'obstruction': [39],
 'earlier': [120],
 'ramp_closed': [179],
}
EVIDENCE={
0:'Right hand shoulder blocked',2:'Stationary traffic',3:'Drive with caution',5:'Expect delays',6:'in the middle lane',8:'Restrictions due to accident',
14:'Stationary traffic',15:'Slow traffic',16:'Drive with caution',19:'Stationary traffic',21:'#1 lane blocked',23:'Drive with caution',24:'Right lane blocked. Expect delays.',
25:'Lane blocked',26:'Lane blocked',27:'Right lane blocked',31:'Three lanes blocked',32:'Right lane blocked and right hand shoulder blocked',34:'Two lanes blocked',36:'Right hand shoulder blocked',38:'Drive with caution',
39:'Obstruction on roadway {something that does block the road or part of it}',44:'Slow traffic',47:'Drive with caution',53:'Lane blocked',57:'Slow traffic',58:'Restrictions due to accident',63:'Lane blocked',65:'Lane blocked',78:'Lane blocked',
83:'Hard shoulder blocked',84:'shoulder blocked',85:'Left lane blocked',88:'Lane blocked',96:'Right lane blocked',97:'Right lane blocked',105:'Left lane blocked',107:'Fast lane blocked',111:'Two lanes blocked due to recovery work and accident',112:'#4 lane blocked',113:'Hard shoulder blocked',115:'Delays and right lane blocked',116:'Lane blocked',117:'Lane blocked',120:'Earlier accident',
121:'Right hand shoulder blocked and right and left lane blocked',124:'Right hand shoulder blocked',126:'Right hand shoulder blocked',127:'#1 lane blocked',128:'Lane blocked',129:'#2 lane blocked',130:'Right hand shoulder blocked',133:'Right hand shoulder blocked',134:'Left lane blocked',135:'Lane blocked',137:'#2 lane blocked',139:'Fast lane blocked',140:'#1 lane blocked',143:'shoulder closed',145:'#1 and #2 lane blocked',147:'Restrictions due to accident',155:'Left lane blocked',159:'Restrictions due to accident',162:'Right hand shoulder blocked',163:'Right lane blocked',164:'Lane blocked',169:'Two Right lane blocked',178:'Three lanes blocked',179:'Entry ramp to US-422 Westbound from US-222-BR Northbound closed due to accident.',180:'Right hand shoulder blocked',183:'Left hand shoulder blocked',190:'shoulder blocked',198:'Right lane closed',202:'Right lane blocked and shoulder blocked',206:'Left lane blocked',209:'#2 lane blocked',211:'Slow lane blocked',224:'Right lane blocked',
}
CN={'shoulder':'路肩受阻/关闭','lane':'行车道受阻/关闭','stationary':'交通停滞','slow':'交通缓慢','expected_delay':'预计延误提示','delay':'报告延误','restriction':'限制通行但范围未说明','caution':'仅谨慎驾驶提示','lane_location':'仅说明事故所在车道','obstruction':'道路障碍但范围未说明','earlier':'先前事故提示','ramp_closed':'入口匝道关闭'}
SPECIAL={
0:'文字中的Northbound与street字段末尾S方向提示不同，需核对道路方向；路肩受阻不等于行车道受阻。',
6:'in the middle lane只说明事故位置，未明确阻断或关闭。',
21:'#1是车道编号，不是事故等级。',
39:'大括号内容是障碍术语解释，未说明整路关闭或受阻车道数。',
84:'受阻对象是出口匝道的路肩，不能读成整个出口匝道关闭。',
107:'Fast lane是车道称呼，不能据此认定车速快或影响轻。',
111:'同时出现recovery work，可能含事故后的清障状态；无法确定是否首次报告。',
112:'#4是车道编号，不是4条车道或Severity=4。',
120:'Earlier accident表明先前事故，未明确说明当前已恢复通行。',
121:'明确右侧路肩及左右车道受阻，总车道数和剩余通行能力未知。',
139:'Fast lane是车道称呼，不是实时交通速度。',
143:'closed修饰shoulder；关闭的是入口匝道路肩，非整个匝道。',
145:'明确编号1和2两条车道受阻，不能把车道编号当成影响等级。',
169:'Two Right lane存在单复数不规范，暂按两条右侧车道理解；需核对数量。',
179:'明确关闭入口匝道，不代表主线道路完全关闭。',
190:'受阻对象是出口匝道路肩，未说明整条匝道关闭。',
198:'Right lane closed表示右侧车道关闭，不代表整路关闭。',
211:'Slow lane是车道称呼；没有报告Slow traffic，不能据此标为交通缓慢。',
}

def main():
    input_a=OUT/'blind_review_A.csv'; input_b=OUT/'blind_review_B.csv'
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [input_a,input_b]}
    a=pd.read_csv(input_a,keep_default_na=False)
    assert len(a)==225 and a.card_id.tolist()==[f'C{i:04d}' for i in range(225)]
    rows=[]
    for i,r in a.iterrows():
        tags=[k for k,v in GROUPS.items() if i in v]
        evidence=EVIDENCE.get(i,'')
        assert not evidence or evidence in r.description, (i,evidence)
        result=r.to_dict()
        factual=bool(set(tags)-{'caution','earlier','lane_location'})
        blocking=[]
        for t in ['lane','shoulder','ramp_closed','obstruction']:
            if t in tags: blocking.append(CN[t])
        result.update({
          'evidence_sufficient':'部分' if factual else '不足',
          'impact_grade_or_range':'无法判断',
          'blocked_lanes_evidence':('；'.join(blocking)+'；原文：'+evidence) if blocking else '未明确说明阻断；未提及不等于无阻断',
          'confidence':'不适用（无等级判断）',
          'note':SPECIAL.get(i,('仅有事故及位置描述，未提供交通影响状态。' if not tags else '有局部状态或提示，缺少统一等级映射及影响量化依据。')),
          'evidence_tags':'；'.join(CN[t] for t in tags) or '仅事故与位置',
          'evidence_quote':evidence or r.description,
          'lane_blockage':'明确存在' if 'lane' in tags else '未提及',
          'shoulder_blockage':'明确存在' if 'shoulder' in tags else '未提及',
          'ramp_closure':'明确存在' if 'ramp_closed' in tags else '未提及',
          'whole_main_road_closure':'未提及',
          'reopened':'未提及',
          'traffic_state':next((CN[t] for t in ['stationary','slow','delay','expected_delay'] if t in tags),'未提及'),
          'status_conflict':'未发现明确开放/关闭矛盾（仅本段文本）',
          'fact_extraction_confidence':'中' if i in [0,6,39,120,169] else '高',
          'review_origin':'AI辅助语义审核；非双人独立人工审核',
          'review_date':'2026-12-07',
          'grade_basis_status':'未取得统一提供商等级规则；不重标Severity',
          'recording_time_status':'描述快照时点未知，不能认定为事故初始信息',
        })
        rows.append(result)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'ai_assisted_review_225.csv',index=False,encoding='utf-8-sig')
    out.loc[out.card_id.isin([f'C{i:04d}' for i in SPECIAL])].to_csv(OUT/'ai_review_attention_cases.csv',index=False,encoding='utf-8-sig')
    saved=pd.read_csv(OUT/'ai_assisted_review_225.csv',keep_default_na=False)
    assert saved[a.columns[:6]].equals(a[a.columns[:6]])
    assert saved[['evidence_sufficient','impact_grade_or_range','blocked_lanes_evidence','confidence','note']].ne('').all().all()
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [input_a,input_b]}
    summary={'reviewed_rows':len(out),'grade_assigned':0,'evidence_sufficient':out.evidence_sufficient.value_counts().to_dict(),'tags_nonexclusive':{CN[k]:len(v) for k,v in GROUPS.items()},'generic_accident_location':int(out.evidence_tags.eq('仅事故与位置').sum()),'attention_cases':len(SPECIAL),'reviewer':'single AI; semantic review with explicit card assignments','blind_source_label_key_read':False,'ab_input_sha256':before,'verification':'225 IDs aligned; original six context columns unchanged; all evidence quotes present verbatim; all five review fields filled; original A/B hashes unchanged','limits':'No inter-rater agreement, population prevalence estimate, label-error verdict, or model improvement claim.'}
    (OUT/'ai_review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    notes='''AI辅助审核说明（2026-12-07）
已逐条阅读225条Description，采用明确卡号的语义标记并输出结构化事实证据。审核者是单个AI，未模拟两位人类、未计算独立一致率。未读取review_key中的来源和原等级。
evidence_sufficient表示针对原Severity精确等级的证据充分性：具体交通状态但缺少等级规则为“部分”；仅位置、注意驾驶、事故在某车道或先前事故提示为“不足”。所有等级均填“无法判断”，原因包括缺少统一等级映射；不能解释成225条原标签均错误或等级客观不可判。
事实提取置信度与等级置信度不同：可高置信提取“右侧车道阻断”，仍无法可靠给Severity数值。
未提及不等于明确否定。车道编号不等于车道数量；Slow lane不是Slow traffic；shoulder closed不是整条匝道关闭。开放/关闭矛盾结论仅针对单条文本，不否定之前成对报告中的状态变化。
本轮全部225条为既有按来源/年份/1与2级分层抽样的报告。统计仅描述此样本，不估计全数据比例，不涉及97对跨源候选或82对精确键分歧的逐对裁决。
原A/B表保持独立人工待填。若后续仅使用AI辅助审核，应在项目报告中明确说明，不能写成双人盲审。此结果可用于定位信息缺口、准备后续对照；不可直接重标训练集。
'''
    (OUT/'ai_review_notes.txt').write_text(notes,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
