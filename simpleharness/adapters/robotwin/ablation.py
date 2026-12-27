"""RoboTwin paired control. Only high-level paired target generation changes."""
from simpleharness.manipulation.aligned import Controller


def condition(campaign):
    return 'basic' if campaign.startswith('robotwin-shared-basic-') else 'full'


class BasicController(Controller):
    def dispatch(self, op, args):
        if op in ('carry','matches'):
            raise ValueError('Unavailable operation')
        return super().dispatch(op,args)


def without_carry_guide(guide):
    # The entire carry instruction has its own line. Retain general guidance
    # on independent items in both groups.
    lines = [line for line in guide.splitlines(keepends=True) if 'robo.carry(' in line]
    if len(lines) != 1 or not lines[0].startswith('When transporting two confirmed grasps,'):
        raise ValueError('Review carry guide')
    return guide.replace(lines[0], '')


def basic_api(script, guide):
    marker = 'env = dict(robo=robo'
    if script.count(marker) != 1:
        raise ValueError('Review worker bindings')
    script = script.replace(marker, 'del robo.carry, robo.pair, robo.matches\n'+marker)
    # Preserve the normal sync/dual, motion previews and all measured-feedback guards.
    for clause in ('robo.pair() snapshots measured poses with .relative(), .arc(center,axis,deg,shift=(0,0,0)), '
                   '.coupled(arm,(xyz,wxyz)) and .check(left,right). The last two transforms return or check poses in left,right order. ',
                   'robo.matches(left_list,right_list,limit=8) ranks up to 64 pairs by path cost. Each entry in candidates includes indices i,j and poses by arm. '):
        if guide.count(clause) != 1:
            raise ValueError('Review coordination guide')
        guide = guide.replace(clause,'')
    return script,without_carry_guide(guide)
