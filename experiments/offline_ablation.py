"""Offline RoboTwin policy views. No launcher, planner, simulator or scoring entry."""
from simpleharness.core.episode import program
from simpleharness.adapters.robotwin.ablation import without_carry_guide

VARIANTS = ('full', 'no-carry', 'no-grip')
HIDDEN = {'gap', 'opening', 'grip', 'last_event', 'support_recheck'}
LOSS = {'grip_unsettled', 'left_gap_decreased', 'left_empty_or_lost', 'right_gap_decreased', 'right_empty_or_lost'}


def without_grip(value):
    if isinstance(value, dict):
        return {k: ('motion_stopped' if k == 'stopped' and v in LOSS else without_grip(v))
                for k, v in value.items() if k not in HIDDEN}
    if isinstance(value, (list, tuple)):
        return [without_grip(v) for v in value]
    return value


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('The worker or prompt has changed. Review the offline conditions.')
    return text.replace(old, new)


class PolicyView:
    """Filter only what the Cell sees. All motion still uses the original controller."""
    def __init__(self, controller, variant):
        if controller.benchmark != 'robotwin' or variant not in VARIANTS:
            raise ValueError('Unknown RoboTwin condition')
        self.ctrl, self.variant = controller, variant
        self.source = controller.source
        self.append_crops = controller.append_crops

    def worker_script(self):
        script = program()
        marker = 'env = dict(robo=robo'
        if self.variant == 'no-carry':
            return replace_once(script, marker, 'del robo.carry\n' + marker)
        return script

    def instructions(self, prompt, api):
        if self.variant == 'no-carry':
            api = without_carry_guide(api)
        if self.variant == 'no-grip':
            prompt = replace_once(prompt, 'command and measured opening, gap in metres', 'command')
            prompt = replace_once(prompt, 'Opening on empty closure ~.18; gap=max(0,.11*opening-.02). '
                                  'Measure before and after lifting. ', '')
            api = ''.join(line for line in api.splitlines(keepends=True)
                          if not line.startswith('For measured grippers,'))
            api = replace_once(api, 'measured grip, last_event and ', '')
            api = replace_once(api, 'grip, last_event, ', '')
            api = replace_once(api, 'An unknown gap cannot establish contact. ', '')
            api = replace_once(api, 'Only for platforms without measured grippers and with movable fingers, '
                               'use verified=True after visual confirmation. It cannot override measured grip checks.', 'Verify support visually.')
        return prompt, api

    def state(self):
        state = self.ctrl.state()
        return without_grip(state) if self.variant == 'no-grip' else state

    def capture(self):
        return self.ctrl.capture()

    def dispatch(self, op, args):
        if self.variant == 'no-carry' and op == 'carry':
            raise ValueError('Unavailable motion')
        try:
            result = self.ctrl.dispatch(op, args)
        except ValueError as exc:
            if self.variant == 'no-grip' and str(exc).startswith(
                    ('Grip loss on ', 'left support ', 'right support ', 'Gripper still closing.', 'Other gripper still closing')):
                raise ValueError('Motion rejected') from None
            raise
        return without_grip(result) if self.variant == 'no-grip' else result
