"""Installed in the isolated Cell interpreter before the first policy reply."""
from r5_dual import Pair, Check


class Snapshot(Pair):
    def __init__(self):
        state = robo.state()
        self.step = state['step']
        super().__init__({},dict(tcp={a:state[a] for a in ('left','right')}))

    def check(self, left=None, right=None, *, linear=False):
        if robo.state()['step'] != self.step:
            raise ValueError('Refresh robo.pair() after movement')
        try:
            return Check(passed=True, **vars(dual(left,right,linear,True)))
        except ValueError as exc:
            return Check(passed=False,reason=str(exc))


def dual(left=None, right=None, linear=False, preview=False):
    poses = {a:v for a,v in zip(('left','right'),(left,right)) if v is not None}
    if not poses:
        raise ValueError('Supply one or two targets')
    return act(poses,linear=linear,preview=preview)


robo.look = lambda camera, *, crop=None, zoom=1, marks=(): call('look', camera, crop, zoom, marks)
robo.pair = Snapshot
robo.dual = dual
robo.preview = lambda *args, **kw: Snapshot().check(*args, **kw)
robo.matches = lambda left,right,limit=8,linear=False: call('matches',left,right,limit,linear)
robo.carry = lambda center,separation=None,preview=True,verified=False: motion(
    'carry',[center,separation,verified],preview)
robo.turn = lambda arm,pivot,axis,deg,rise=0.,tolerance=.004,preview=True,verified=False: motion(
    'turn',[arm,pivot,axis,deg,rise,tolerance,verified],preview)
robo.release = lambda arm,preview=True,verified=False: motion('release',[arm,verified],preview)
robo.refine_axis = lambda points,pivot,axis,radius,span: call('refine_axis',points,pivot,axis,radius,span)
robo.track = lambda name,pixel=None,z=None: call('track',name,pixel,z)
robo.watch = lambda arm,pixel,z=None,pair=None: call('watch',arm,pixel,z,pair)
robo.suggest = lambda poses,linear=False: call('suggest',poses,linear)
robo.region = lambda name,pixels,z,camera='head': call('region',name,pixels,z,camera)
robo.landmark = lambda arm,pixel,check=False: call('landmark',arm,pixel,check)
robo.fit_head = lambda: call('fit_head')
robo.approaches = lambda poses,distances=(.12,.09,.06,.04): call('approaches',poses,distances)
robo.tilts = lambda poses,angles=(-5,-10,-20,-30,-40,-45,5,15): call('tilts',poses,angles)
