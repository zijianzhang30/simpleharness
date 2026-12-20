"""Build a standalone read-only comparison. No scripts, downloads or frame access."""
from html import escape
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root/name).read_text())


def bar(t, limit, label):
    colors=['#246970','#d68a32','#a4adb9']
    values=[t[k] for k in ['tool_s','other_s','startup_and_finish_s']]
    spans=''.join(f'<span style="width:{100*x/limit:.3f}%;background:{color}" title="{s} {x:.1f} 秒"></span>'
                  for x,color,s in zip(values,colors,['工具','等待回复等','启动和收尾']))
    return f'<tr><th>{label}</th><td>{spans}</td>'+''.join(f'<td>{x:.0f}</td>' for x in values+[t['wall_s']])+'</tr>'


def seconds():
    r=read('timing.json')
    lib=read('libero-timing.json')
    rows=[('LIBERO 12 轮平均',lib['native380-20261217']['mean']),
          ('R5 八题平均',r['mean'])]+[(t['run'][:5],t) for t in r['rows']]
    return """<h2>单题耗时分布 <small>秒</small></h2>
    <table class="bars"><tr><th>首轮</th><th>同一比例尺</th><th>工具</th><th>等待等</th><th>启动收尾</th><th>总计</th></tr>""" + ''.join(
        bar(row,1000,name) for name,row in rows)+"""</table>
    <p>青色为执行代码、调用机器人等，橙色包括等模型回复与传输，灰色为策略之外的时间。
    数据按秒独立取整。R5 根据原始文件时间戳和观测计时近似拆分。LIBERO 使用日志记录的工具耗时。两组任务与运行环境不同。</p>"""


def comparison(task, tag, rows, profile):
    name=task+'_'+tag
    nut=task=='L3-02'
    codes={x['turn']:x['code'] for x in map(json.loads,(root/name/'turns.jsonl').read_text().splitlines()) if 'code' in x}
    hits=profile['success']
    peak=max(r['peak'] for r in rows if r['samples'])
    title='首轮' if tag=='sol02' else '加工具和提示'
    body=[f"""<article><h3>{title} · {'通过' if hits else '未通过'}</h3>
        <b>峰值 {peak:.2f}°</b>　拒绝 {profile['rejected']}/{len(rows)}　语法错误 {len(profile['invalid_syntax'])} 段
        <p>{name}　{profile['policy_s']:.0f} 秒策略耗时</p>"""]
    for r in rows:
        op={'move':'移动','gripper':'夹爪','sync':'同步'}[r['op']]
        arm={'left':'左','right':'右','both':'双臂'}[r['arm']]
        kind={'rejected':'拒绝','action_timeout':'动作超时','completed':'到位','collision_blocked':'受阻'}.get(r['state'],r['state'])
        if not r['samples']:
            obs='无物理采样'
        elif nut:
            obs=f"{'持杆' if r['body'] else '未持杆'} · 双持 {r['dual_ticks']} 帧 · {r['angle']:.2f}°"
        else:
            obs=f"{r['angle']:.1f}° · 同推 {r['push']:.1f} mm · 入框 {r['books']}/2"
        style='ok' if r['state']=='completed' else 'bad'
        body.append(f"""<details><summary><strong>{r['n']:02d}</strong> {arm}{op}
            <em class="{style}">{escape(kind)}</em>　{obs}</summary>
            <p>Cell {r['cell']} · {r['steps']} 控制步 · {escape(r['reason'])}</p>
            <pre>{escape(codes[r['cell']])}</pre></details>""")
    return ''.join(body)+'</article>'


def build():
    data=read('trace.json')
    audit=read('audit.json')
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>LLM4Robot 双臂操作对照</title>
    <style>
    body{margin:auto;padding:4vw;max-width:1140px;font:15px/1.6 system-ui,sans-serif;color:#20364a;background:#f4f6f8}
    h1,h2{line-height:1.3}h2{margin-top:2em}small,p{color:#546677}a,b,strong,.ok{color:#17666b}
    table{border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;width:100%}
    td,th{border-bottom:1px solid #eaedf1;text-align:right;padding:5px}
    th:first-child,td:nth-child(2){text-align:left}td:nth-child(2){width:46%;white-space:nowrap}
    span{display:inline-block;height:1em;vertical-align:middle}
    section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}
    article{background:white;border-radius:10px;padding:1em}
    details{border-top:1px solid #edf0f2;padding:.5em 0;font-size:14px}
    summary{cursor:pointer;font-variant-numeric:tabular-nums}summary:hover{background:#ecf8f8}
    em{font-style:normal}.bad{color:#a94b12}pre{overflow:auto;max-height:22em;background:#f4f6f8;padding:10px}
    @media(max-width:900px){section{display:block}article{margin-bottom:1em}table{font-size:12px}td:nth-child(2){width:21%}}
    </style><body><header>LLM4Robot-Bench　/　2026.12.18　/　Sol 6.2 High　/　73000</header>
    <h1>双臂精密操作对照</h1>
    <a href="#L3-02">拧螺母</a>　<a href="#L3-03">转书入框</a>　<a href="report.md">实验报告</a>"""
    html+=seconds()
    for task, title, note in [
        ('L3-02','拧螺母','角度为螺母相对杆的转角。双持帧数按本次动作内已提杆且同时握住杆、螺母的原生评测记录计算。'),
        ('L3-03','转书入框','角度为评分器给出的共同旋转进度，要求 360°。同推为双臂同时推动的累计距离。')]:
        html+=f'<h2 id="{task}">{task}　{title}</h2><p>{note} 点击动作查看所在整段代码。到位只表示控制器反馈。无物理采样的动作不推算进度。</p><section>'
        for group,tag in [('current','sol02'),('contact','contact01')]:
            html+=comparison(task,tag,data[task+'_'+tag],audit[group][task])
        html+='</section>'
    (root/'comparison.html').write_text(html+'</body></html>\n')


if __name__=='__main__':
    build()
