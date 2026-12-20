"""Render E-group observation replays from original RGB files and the native trace.
Usage: python export.py /path/to/runs/eval /path/to/NotoSansCJK-Regular.ttc
"""
from functools import lru_cache
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]).resolve()
fontfile = sys.argv[2]
if __name__ == '__main__':
    data = json.loads((here.parent / 'native.json').read_bytes())
mint, pale, orange = '#65e5c3', '#afc3d8', '#ffbf75'
fps = 25


@lru_cache(None)
def font(size):
    return ImageFont.truetype(fontfile, size, index=2)


def labels(file, nut, n, total, action, obs, elapsed, criteria):
    page = Image.new('RGB', (1920,1080), '#0c1724')
    pen = ImageDraw.Draw(page)
    def text(x,y,title,size=29,color='#f1f6fd',anchor='lm'):
        assert pen.textlength(title,font(size=font(size).size)) < (1920-x if anchor=='lm' else x), title
        pen.text((x,y),title,font=font(size),fill=color,anchor=anchor)
    text(28,43,'LLM4Robot   /   E 组',30,mint)
    text(350,42,'L3-02   拧螺母' if nut else 'L3-03   旋转书堆',36)
    text(985,44,'决策关键帧   ·   非实时',25,pale)
    text(1410,44,f'仿真  +{elapsed:.2f} s',26,pale)
    text(1894,43,f'决策  {n:02d} / {total}',32,anchor='rm')
    pen.rectangle((24,82,1895,85),'#28394a')
    if n:
        pen.rectangle((24,82,24+round(1871*n/total),85),mint)
    text(1210,116,'左手腕相机',24,mint)
    text(1210,551,'右手腕相机',24,mint)
    if n:
        name={'left':'左手','right':'右手','both':'双手'}[action['arm']]
        name+={'move':'移动','gripper':'调整夹爪','sync':'同步移动'}[action['op']]
        status={'completed':'','rejected':' · 规划拒绝','action_timeout':' · 动作超时',
                'collision_blocked':' · 碰撞受阻','executing':' · 环境终止'}.get(action['state'], ' · '+action['state'])
    else:
        name,status='初始状态',''
    if nut:
        track=action.get('tracking',{})
        pivot=track.get('pivot_deg')
        notes={n: f'目测摆角 {pivot:+.0f}°'} if pivot is not None else {}
        if track.get('visual')=='unknown':
            notes[n]='估计不确定'
        # R5 public left and right correspond to the opposite asset names.
        l,r=[obs['robot'][v]['gripper_width_m']*1000 for v in ('right','left')]
        stats=[f'左手开度   {l:.1f} mm', f'右手开度   {r:.1f} mm',f'螺母相对转角   {criteria.get("angle",0):.1f}°']
    else:
        track=action.get('tracking',{})
        gap=track.get('spread_deg')
        notes={n: f'目测层间差 {gap:.1f}°'} if gap is not None else {}
        if track.get('visual')=='unknown':
            notes[n]='估计不确定'
        angles=criteria.get('angles',{})
        stats=[f"上层   {angles.get('upper_book',0):.1f}°",f"下层   {angles.get('lower_book',0):.1f}°",
               f"共同   {criteria.get('angle',0):.1f}° / 360°", f"同时推移   {criteria.get('push',0):.1f} mm"]
    message=name+status
    if n in notes:
        message+='     '+notes[n]
    text(28,1021,message,31,orange if status or n==total else mint)
    width=sum(pen.textlength(t,font(27)) for t in stats)+36*(len(stats)-1)
    x=1890-width
    assert x>pen.textlength(message,font(31))+48
    for s in stats:
        text(x,1021,s,27)
        x+=pen.textlength(s,font(27))+36
    page.save(file, compress_level=1)
    return message


def run(name,slug):
    r=data[name]
    nut=name.startswith('L3-02')
    path=source/name
    obs=[e['observation'] for e in map(json.loads,(path/'episode.jsonl').open())
         if e['event'] in ('reset','transition','action_rejected')]
    assert len(obs)==r['decisions']+1
    frames,marks,criteria=[],[],{}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        count=0
        for n,(o,a) in enumerate(zip(obs,[{}]+r['trace'])):
            assert a.get('n',0)==n
            for cam in o['rgb']:
                assert cam['path']==f"frames/{cam['camera']}/{n:06d}.ppm"
            assert len(o['rgb'])==3
            if a.get('samples'):
                criteria=a
            delta=o['time_s']-obs[0]['time_s']
            message=labels(folder/f'm{n:03d}.png',nut,n,r['decisions'],a,o,delta,criteria)
            length=55 if n==0 else 90 if n==r['decisions'] else 16 if a['state']=='rejected' else 35 if nut else 25
            marks.append(dict(step=n,video_s=count/fps,sim_s=round(delta,4),label=message))
            count+=length
            frames.extend([f"file 'f{n:03d}.png'",f'duration {length/fps:.2f}'])
        # Cam names follow the scene assets. The labels use the public policy arms.
        args=['ffmpeg','-v','error','-nostdin','-filter_complex_threads','3']
        for pattern in [folder/'m%03d.png']+[path/'frames'/v/'%06d.ppm' for v in ('overview','right_wrist','left_wrist')]:
            args+=['-framerate','1','-i',str(pattern)]
        filters=('[1:v]scale=1168:870:flags=lanczos[main];[2:v]scale=688:387:flags=lanczos[l];'
                 '[3:v]scale=688:387:flags=lanczos[r];[0:v][main]overlay=24:100:format=rgb[x];'
                 '[x][l]overlay=1208:138:format=rgb[y];[y][r]overlay=1208:572:format=rgb,format=rgb24')
        sp.run(args+['-filter_complex',filters,'-start_number','0','-compression_level','1',str(folder/'f%03d.png')],check=True)
        frames.append(f"file 'f{len(obs)-1:03d}.png'")
        (folder/'list.txt').write_text('\n'.join(frames)+'\n')
        dest=here/f'{slug}.mp4'
        sp.run(['ffmpeg','-v','error','-nostdin','-y','-f','concat','-i',str(folder/'list.txt'),
                '-vf','fps=25,format=yuv420p','-frames:v',str(count),'-an','-c:v','libx264','-threads','6',
                '-crf','16','-preset','veryfast','-g','25','-movflags','+faststart',str(dest)],check=True)
        (here/f'{slug}.json').write_text(json.dumps(dict(run=name,duration_s=count/fps,frames=marks),
                                                  ensure_ascii=False,indent=2)+'\n')
        print(dest, count/fps, flush=True)


if __name__=='__main__':
    for task,slug in [(2,'E-nut'),(3,'E-books')]:
        if len(sys.argv)==3 or str(task) in sys.argv[3:]:
            run(f'L3-0{task}_abe73001',slug)
