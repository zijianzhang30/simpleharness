"""Current views and measured transitions for H2's native python/finish tools."""

from dataclasses import asdict

from simpleharness.feedback.motion_review import MotionReview, recovery_hint


class CellObservations:
    """One per episode. Keep image pixels out of the text sent to the model."""

    def __init__(self, advisor=None, *, stall_recovery_hint=False):
        self.initial = None
        self.advisor = advisor
        self.stall_recovery_hint = stall_recovery_hint
        self.review = MotionReview()
        self.last_transition = None

    def capture(self, robot, memory, record):
        fixed = robot.observe("agentview")
        wrist = robot.observe("wrist")
        state = fixed.state
        if state != wrist.state:
            raise RuntimeError("robot moved between paired observations")
        history = memory.search()[-5:]
        packet = dict(frames=[fixed.id, wrist.id], state=dict(asdict(state), pose6=state.pose6),
                      transitions=[asdict(t) for t in history])
        views = [fixed.rgb, wrist.rgb]
        if history and history[-1].id != self.last_transition:
            t = history[-1]
            review = self.review.packet(t, fixed, wrist, memory.read, views, True)
            self.last_transition = t.id
            if review:
                packet["review"] = review
                record(dict(event="motion_review", **review))
                if self.stall_recovery_hint:
                    hint = recovery_hint(history, state.eef_pos)
                    if hint:
                        packet["recovery"] = hint
                        record(dict(event="stall_recovery_hint", **hint))
        record(dict(event="cell_observation", frames=packet["frames"], step=state.step,
                    transitions=[t.id for t in history], views=len(views)))
        return packet, views

    def start(self, robot, memory, record):
        if self.initial is not None:
            raise RuntimeError("use fresh observations for each episode")
        # The host attaches the corresponding step-zero RGB files to the task card.
        self.initial, _ = self.capture(robot, memory, record)

    def feedback(self, robot, memory, record, displayed):
        if self.initial is None:
            raise RuntimeError("missing initial observation")
        packet, views = self.capture(robot, memory, record)
        if self.advisor is not None:
            advice = self.advisor.recovery(packet, views)
            if advice:
                packet["advisor"] = advice
        # Preserve explicit look() output after the current and any review views.
        displayed[:0] = views
        return packet


CELL_HINT = """
Use the python tool for one persistent Cell at a time. Combine measurement, calculation
and compatible actions in the same Cell until the next decision needs a fresh view.
Check t.ok before every dependent action and t.holding when carrying. Stop the segment
on uncertainty. After a stall, compare requested and measured travel before replanning.
If a path is clear, robo.move(pose=end, via=[p1,p2]) blends intermediate poses.
For a checked sequence use t = robo.move(phases=[["pose",p],["close"]]).
Follow t.ok and t.holding before continuing. Stop before contact or when clearance is unclear.
Each observation starts with agentview and wrist RGB, in frames order. It includes live
state and the last five transitions at most. A stall review may add the preceding pair.
Images requested with look follow those views. Use finish to stop. The environment scores.
"""

# Keep this ablation independent of motion recovery and camera orientation.
LAYOUT_HINT = (
    "For a divided target, map the openings before picking. Compare opposite rim and "
    "divider points in 3D. Resolve relative names by contrasting neighboring spaces, "
    "including narrow subdivisions. A pixel inside may measure a wall. Aim for the "
    "opening center with object and finger clearance.\n"
)
