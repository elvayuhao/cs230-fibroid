"""Local-only diagnostic page; no web hosting, training, or acceptance writes."""
from __future__ import annotations
import html
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127.texture_presentation import load_evidence, OUTPUT


def render(evidence):
    summary, audit = evidence['summary'], evidence['audit']
    cards = []
    for case in summary['cases']:
        pid = case['patient']
        reasons = '; '.join(f"{role}: {d['ineligible']}" for role,d in case['decisions'].items() if 'ineligible' in d)
        good = pid in audit['eligible_patients']
        body = (f'<img loading="lazy" src="{pid}/panel.png" alt="{pid}: original, equal-energy texture edit, signed difference, lesion and three shams">'
                if good else '<div class="empty">没有生成编辑图。完整 lesion + 三个 sham 组合不满足规则，保留排除，不使用替代图。</div>')
        detail = ''.join(f'<tr><td>{html.escape(role)}</td><td>{d.get("candidate_count", "—")}</td><td>{d.get("dy", "—")} / {d.get("dx", "—")}</td><td>{d.get("context_mae", "—")}</td></tr>' for role,d in case['decisions'].items())
        cards.append(f'<article class="case" id="{pid}"><h3>{pid} <span>{"8例中可计算" if good else "不满足规则 · 保留失败"}</span></h3>{body}<p>{html.escape(reasons) if reasons else "图为最高剂量（dose=1），仍是等能量的局部假设性改动，不代表真实病灶消失。青线为固定编辑区域。"}</p><details><summary>供区选择证据</summary><table><tr><th>角色</th><th>候选数</th><th>dy / dx</th><th>周围纹理 MAE</th></tr>{detail}</table></details></article>')
    rows = ''.join(f'<tr><td>{r["method"]}</td><td>{r["dose"]:g}</td><td>{r["positive"]}/{r["n"]}</td><td>{r["median_raw_contrast"]:+.7f}</td><td>{r["median_normalized_contrast"]:+.7f}</td></tr>' for r in evidence['same_eight_comparison'])
    links = ''.join(f'<a href="#{c["patient"]}">{c["patient"].split("_")[-1]}{" · 排除" if c["patient"] in audit["excluded_patients"] else ""}</a>' for c in summary['cases'])
    return f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Elva MRI · 反事实纹理诊断</title><link rel="stylesheet" href="../qualitative_review_v1/dist/review.css"><style>.case{{border-top:1px solid #36515d;padding:24px 0}}.case img{{display:block;width:100%;max-width:960px;height:auto}}.case h3 span{{font-size:1rem;color:#8de0cc;margin-left:1rem}}.empty{{padding:32px;background:#301f23;border-left:4px solid #e6ab91}}nav{{display:flex;flex-wrap:wrap;gap:16px}}.jump{{position:sticky;top:0;background:#142630;padding:12px;z-index:1}}td,th{{padding:12px}}.code{{overflow-wrap:anywhere;font-size:.875rem}}</style></head><body>
<header><span class="eyebrow">TRAIN-ONLY / FROZEN MODEL / LOCAL ONLY</span><h1>纹理改动，<span>是否真的有意义？</span></h1><p>原始输入、等能量编辑、差值图。这里不是分割预测，也不是新的 Dice 成绩。</p><nav><a href="../qualitative_review_v1/dist/index.html">分割输入 / 输出复盘</a><a href="../qualitative_review_v1/dist/external.html">新数据分割</a><a href="../dashboard/dist/index.html">完整实验 Atlas</a></nav></header>
<main><div class="stats"><article><strong>12</strong><p>固定 TRAIN 患者</p></article><article><strong>8 / 4</strong><p>可计算 / 排除保留</p></article><article><strong>96</strong><p>编辑图：8例 × 4位置 × 3剂量</p></article><article><strong>112</strong><p>独立完整模型复算</p></article></div>
<div class="notice"><b>审核通过的是“诊断可复现”，不是“反事实有效”。</b>最高剂量6/8为正，最低剂量仅4/8且中位数为负；另有4/12无合规供区。仍不能证明真实健康组织，也不能启动 CF-guided hardship。</div>
<section><h2>这次做了什么</h2><p>从同一张 MRI 的标注子宫壁中寻找纹理供区，用固定的周围纹理匹配规则平移到 lesion / 3个等面积 sham。供区必须避开肌瘤标注至少3像素，不与目标重叠。选供区不看模型分数；没有合规供区就排除，不降低门槛。四个位置统一改动能量，剂量为0.25 / 0.5 / 1。</p><p>模型仍是原始 W0；0次 optimizer 更新，0个 validation/test 像素。不是已验证的“健康组织重建”，编辑边界和解剖合理性仍需独立领域审阅。</p></section>
<section><h2>同样8位患者的探索性对照</h2><p>数值 = lesion 特征变化 − 三个 sham 的中位变化。正数仅代表相对敏感性，不是正确分割或因果证据。旧方法从原12例中取同样8例，避免拿8例直接对比12例；各方法自身等能量，但方法间的绝对改动幅度可能不同，不能当严格方法优劣试验。</p><div class="table-wrap"><table><tr><th>编辑器</th><th>剂量</th><th>正值病例</th><th>原始差值中位数</th><th>归一化差值中位数</th></tr>{rows}</table></div></section>
<section><h2>全部病例 · 包括失败</h2><nav class="jump">{links}</nav>{''.join(cards)}</section>
<section><h2>下一步，不越过证据</h2><p>native-detail 全产物审核与检查点复核已完成；普通 Dropout 对照是 Kuba Step2 尚缺的必做基线，优先于可选 Mean Teacher 付费训练。纹理编辑需要新病例验证、边界/结构审查与医生或领域专家检查，不能因为6/8为正就开启 Step4。</p><p><a href="https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/ae586323c342">已核对的W&amp;B数值曲线和表格（不含MRI）</a></p><p class="code">独立审核 SHA-256: {evidence['audit_sha256']}</p><p>仅在本机查看；未上传本页MRI。原始阴性实验与失败记录不覆盖。</p></section></main></body></html>'''


def main():
    evidence = load_evidence()
    output = OUTPUT/'dashboard.html'
    output.write_text(render(evidence))
    # Refresh the frontend template only; do not rewrite the prior published analysis.json.
    import shutil
    campaign=Path(__file__).resolve().parent
    shutil.copyfile(campaign/'review_dashboard/index.html',campaign/'run_outputs/qualitative_review_v1/dist/index.html')
    print(json.dumps({'dashboard':str(output),'eligible':8,'excluded':4,'protected_training_allowed':False}))


if __name__ == '__main__': main()
