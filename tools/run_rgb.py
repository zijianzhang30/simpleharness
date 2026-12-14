"""One RGB episode on the H2 PyRUA-Lean / RPent LIBERO host."""

import argparse
import json
from pathlib import Path

from simpleharness.libero_rgb import disable_depth, install_recorder, prompt, toolkit_for


def main():
    from pyrualean import play
    from pyrualean.hosts import rpent_libero as host
    from pyrualean.hosts.common import stop_all

    parser = argparse.ArgumentParser(description=__doc__)
    host.add_cell_args(parser)
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--rpent-root")
    parser.add_argument("--cuda-device", type=int)
    parser.add_argument("--max-episode-steps", type=int, default=520)
    parser.add_argument("--reset-steps-used", type=int, default=0,
                        help="host settling cost deducted from the prompt, feedback and gripper step budgets")
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--memory-mode", choices=("M1", "M2", "M3"), default="M1")
    parser.add_argument("--adaptive-motion", action="store_true",
                        help="enable Panda endpoint checks, fine motion and faster stall feedback in M3")
    parser.add_argument("--trajectory-motion", action="store_true",
                        help="use synchronized Panda trajectory tracking in M3 (includes adaptive motion)")
    parser.add_argument("--dual-rgb", action="store_true",
                        help="provide paired global agentview and wrist RGB without depth or calibration")
    parser.add_argument("--segment-cells", action="store_true",
                        help="encourage guarded multi-action Cells and stop on failed checks (adaptive M3)")
    parser.add_argument("--body-description", action="store_true",
                        help="describe Panda geometry and report live approach and jaw axes in RGB state")
    parser.add_argument("--encourage-loop", action="store_true",
                        help="append one optional feedback-loop suggestion to a fresh RGB task prompt")
    parser.add_argument("--planar", choices=("A", "B", "C"),
                        help="paired red-ring plate alignment on an M3 LIBERO-PRO host")
    parser.add_argument("--loop-effort", choices=("high", "low"),
                        help="reasoning effort for the closed-loop Cell in --planar C (default high)")
    parser.add_argument("--from-stall", nargs=3, metavar=("EPISODE", "TRANSITION", "VIEW"),
                        help="replay to an archived M3 stall, then continue with view A, B or C")
    parser.add_argument("--boot-only", action="store_true")
    args = parser.parse_args()
    if args.dual_rgb and (args.planar or args.from_stall):
        parser.error("--dual-rgb requires a fresh RGB episode")
    if args.trajectory_motion or args.segment_cells:
        args.adaptive_motion = True
    if args.body_description and (args.planar or args.from_stall):
        parser.error("--body-description requires a fresh RGB episode")
    if args.adaptive_motion and (args.memory_mode != "M3" or args.from_stall or args.planar):
        parser.error("--adaptive-motion requires a fresh M3 RGB episode")
    if args.encourage_loop and (args.planar or args.from_stall or args.boot_only):
        parser.error("--encourage-loop requires a fresh interactive RGB episode")
    if args.loop_effort and args.planar != "C":
        parser.error("--loop-effort requires --planar C")
    if not 0 <= args.reset_steps_used < args.max_episode_steps:
        parser.error("--reset-steps-used must be non-negative and below the horizon")
    budget = args.max_episode_steps - args.reset_steps_used
    cell = host.cell_from_args(args)
    if args.planar:
        from tools.planar import STARTS, STEPS, install_planar
        if (args.boot_only or args.from_stall or args.memory_mode != "M3" or budget < 85 + STEPS
                or (cell.suite, cell.task, cell.libero_type) != ("libero_goal_swap", 3, "pro")
                or cell.seed not in STARTS):
            parser.error("--planar requires a fresh M3 libero_goal_swap task 3 PRO run, "
                         f"seed in {list(STARTS)} and at least {85 + STEPS} available steps")
    if args.from_stall:
        source, transition, mode = args.from_stall
        if (args.boot_only or args.memory_mode != "M3" or not transition.isdecimal()
                or mode not in ("A", "B", "C")):
            parser.error("--from-stall requires M3, a transition ID and A/B/C, without --boot-only")
        source = Path(source).resolve()
        meta = json.loads((source / "result.json").read_text())
        if any(meta[k] != getattr(cell, k) for k in ("suite", "task", "seed", "max_episode_steps")):
            parser.error("the episode and current simulator settings must match")
    host.resolve_rpent_root(args.rpent_root)
    from robots.libero import robot_spec, tools

    spawn = robot_spec.ProcessDaemon

    def daemon(**kwargs):
        if kwargs["name"] == "env_server":
            cmd = kwargs["cmd"]
            if Path(cmd[1]).name != "env_server.py":
                raise RuntimeError("unexpected LIBERO server entry")
            cmd[1:2] = [str(Path(__file__).resolve()), "--rgb-server"]
        return spawn(**kwargs)

    def build_prompt(arm, card, **kwargs):
        expected = ["agentview", "wrist"] if args.dual_rgb else ["wrist"]
        if list(card.images) != expected:
            raise RuntimeError(f"expected initial RGB cameras in order {expected}")
        return prompt(card.task_language, steps=budget, turns=args.turns, seconds=args.seconds,
                      encourage_loop=args.encourage_loop, adaptive_motion=args.adaptive_motion,
                      describe_body=args.body_description, dual_rgb=args.dual_rgb,
                      segment_cells=args.segment_cells)

    # One fresh process and workspace per episode. Install hooks before tool registration.
    args.output.mkdir(parents=True, exist_ok=False)
    robot_spec.ProcessDaemon = daemon
    joints = install_recorder(tools, dual_rgb=args.dual_rgb)
    if args.planar:
        install_planar(play, tools, joints, args.output, cell.seed, args.planar, args.turns, args.seconds)
    elif args.from_stall:
        from tools.continue_stall import install_handoff
        install_handoff(play, tools, joints, source, args.output, int(transition), mode, budget,
                        args.turns, args.seconds)
    else:
        play.ArmToolkit = toolkit_for(play.ArmToolkit, args.output / "events.jsonl",
                                      joint_positions=joints, memory_mode=args.memory_mode, control_budget=budget,
                                      libero_tools=tools, adaptive_motion=args.adaptive_motion,
                                      dual_rgb=args.dual_rgb, segment_cells=args.segment_cells,
                                      describe_body=args.body_description, trajectory_motion=args.trajectory_motion)
        play.build_prompt = build_prompt
    if args.boot_only:
        toolkit, daemons = host.boot(cell, args.output, env_only=True, rpent_root=args.rpent_root)
        try:
            card = host.dump_card(toolkit, cell, args.output)
            build_prompt("cells", card)
            print(json.dumps({"task": card.task_language, "images": list(card.images),
                              "arm_joints": len(joints(0) or [])}))
        finally:
            stop_all(toolkit, daemons)
        return

    original_argv = play._codex_argv

    def cells_only(*a, **kw):
        argv = original_argv(*a, **kw)
        return [*argv[:-1], "--disable", "apps", "--disable", "shell_tool", "--disable", "image_generation",
                "--disable", "multi_agent_v2", "-c", 'web_search="disabled"', argv[-1]]

    play._codex_argv = cells_only
    if args.planar == "C":
        from tools.planar_loop import run_episode
        result = run_episode(play, host, cell, args.output, seconds=args.seconds, model=args.model,
                             codex_bin="codex", codex_home=None, rpent_root=args.rpent_root,
                             effort=args.loop_effort or "high")
        print(json.dumps({k: result.get(k) for k in ("status", "steps", "policy_wall_s")}))
        if result["status"] != "completed":
            raise SystemExit(1)
        return
    result = play.play_episode(cell, args.output, arm="cells", model=args.model, reasoning_effort="high",
                               max_turns=args.turns, budget_s=args.seconds, max_attempts=1,
                               robot="libero", primitives="no-vla", rpent_root=args.rpent_root,
                               boot_options={"env_only": True}, images="none", feedback="pure")
    print(json.dumps({k: result.get(k) for k in ("status", "environment_success", "env_steps_total", "error")}))
    if result.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--rgb-server"]:
        sys.argv.pop(1)
        from robots.libero import env_server

        disable_depth(env_server)
        env_server.main()
    else:
        main()
