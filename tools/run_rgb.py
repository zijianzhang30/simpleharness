"""One RGB episode on the H2 PyRUA-Lean / RPent LIBERO host."""

import argparse
import json
from pathlib import Path

from simpleharness.adapters.libero.libero_rgb import configure_depth, install_recorder, prompt, toolkit_for


def main(argv=None, *, fixed_camera=None, check_start=None, env_entry=None, codex_bin="codex",
         codex_home=None, advisor_config=()):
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
    parser.add_argument("--critic-model", help="asynchronous visual verifier for paired Cells")
    parser.add_argument("--advisor-model", help="visual planner for the native --paired-cells executor")
    parser.add_argument("--async-advisor", action="store_true",
                        help="run the advisor in the background and deliver fresh advice at Cell boundaries")
    parser.add_argument("--memory-mode", choices=("M1", "M2", "M3"), default="M1")
    parser.add_argument("--adaptive-motion", action="store_true",
                        help="enable Panda endpoint checks, fine motion and faster stall feedback in M3")
    parser.add_argument("--trajectory-motion", action="store_true",
                        help="use synchronized Panda trajectory tracking in M3 (includes adaptive motion)")
    parser.add_argument("--dual-rgb", action="store_true",
                        help="provide paired global agentview and wrist RGB")
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument("--mirror-agentview", action="store_true",
                             help="align the fixed view with LIBERO video for paired Cells")
    orientation.add_argument("--legacy-agentview", dest="mirror_agentview", action="store_false",
                             help="use native fixed camera columns (default)")
    parser.set_defaults(mirror_agentview=False)
    parser.add_argument("--aligned-depth", action="store_true",
                        help="add aligned metric depth to live and saved RGB frames without camera poses")
    parser.add_argument("--pixel-to-3d", action="store_true",
                        help="enable aligned depth and calibrated pixel to world XYZ conversion")
    parser.add_argument("--curobo-transport", action="store_true",
                        help="use --curobo for closed-gripper transport after a vertical lift")
    parser.add_argument("--curobo", type=Path, metavar="PLANNER_PYTHON",
                        help="experimental open-gripper free-space planning for calibrated LIBERO paired Cells")
    parser.add_argument("--no-heightmap", action="store_true",
                        help="omit the height map API and its hint, keeping calibrated point queries")
    parser.add_argument("--motion-budget-hint", action="store_true",
                        help="show nominal transfer costs to the paired Cell policy")
    parser.add_argument("--stall-recovery-hint", action="store_true",
                        help="summarize measured progress after two consecutive stalls in paired Cells")
    parser.add_argument("--confirm-open", action="store_true",
                        help="require a stable open Panda gap before a stationary release can succeed")
    parser.add_argument("--layout-hint", action="store_true",
                        help="prompt for pre-grasp comparison of openings and dividers in paired RGB-D Cells")
    parser.add_argument("--region-measure", action="store_true", help="measure visible XYZ in saved RGB-D crops")
    parser.add_argument("--world-marks", action="store_true", help="project planned XYZ points onto saved views")
    parser.add_argument("--dry-run-moves", action="store_true", help="enable read-only endpoint IK checks")
    parser.add_argument("--agentview-fit", type=Path,
                        help="use open/close calibration pairs instead of simulator camera poses")
    parser.add_argument("--wrist-mount", type=Path,
                        help="saved camera-to-hand fit for wrist pixel_to_3d, requires --agentview-fit")
    parser.add_argument("--wrist-rig", help="expected arm and wrist camera installation ID")
    parser.add_argument("--agentview-intrinsics", type=Path,
                        help="optional rectified RGB 3x3 matrix as a JSON array for --agentview-fit")
    parser.add_argument("--agentview-checks", type=Path,
                        help="optional separate folder with check pairs from the same fixed rig")
    parser.add_argument("--motion-diagnostics", action="store_true",
                        help="report measured Panda residuals, progress, limits and possible slip in M3")
    parser.add_argument("--embodiment", action="store_true",
                        help="include general physical reasoning guidance")
    parser.add_argument("--adaptive-memory", action="store_true",
                        help="compare recent interrupted moves and show both available views in M2/M3")
    parser.add_argument("--recovery-birdview", action="store_true",
                        help="add overhead RGB only to adaptive recovery feedback")
    parser.add_argument("--segment-cells", action="store_true",
                        help="encourage guarded multi-action Cells and stop on failed checks (adaptive M3)")
    parser.add_argument("--body-description", action="store_true",
                        help="describe Panda geometry and report live approach and jaw axes in RGB state")
    parser.add_argument("--robot-model", action="store_true",
                        help="expose static Panda MJCF kinematics in episode memory")
    parser.add_argument("--encourage-loop", action="store_true",
                        help="append one optional feedback-loop suggestion to a fresh RGB task prompt")
    parser.add_argument("--planar", choices=("A", "B", "C"),
                        help="paired red-ring plate alignment on an M3 LIBERO-PRO host")
    parser.add_argument("--loop-effort", choices=("high", "low"),
                        help="reasoning effort for the closed-loop Cell in --planar C (default high)")
    parser.add_argument("--from-stall", nargs=3, metavar=("EPISODE", "TRANSITION", "VIEW"),
                        help="replay to an archived M3 stall, then continue with view A, B or C")
    parser.add_argument("--boot-only", action="store_true")
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--paired-cells", action="store_true",
                          help="native python/finish with paired RGB, recent transitions and guarded 6D moves")
    protocol.add_argument("--duplex", action="store_true",
                        help="stream validated actions, prefetch free flights, blend explicit via points")
    parser.add_argument("--no-prefetch", action="store_true", help="disable speculative planning in duplex")
    parser.add_argument("--no-stream", action="store_true", help="wait for full plans in duplex")
    parser.add_argument('--shared-harness',action='store_true',help='Use shared-v1 on a fresh LIBERO-Pro episode')
    parser.add_argument('--fast',action='store_true',help='Require Fast service for the shared LIBERO planner')
    parser.add_argument('--initial-detail',action='store_true',help='Include the recorded high-resolution initial fixed RGB once')
    parser.add_argument('--review-actions',action='store_true',
                        help='Enable monitored partial opening, stall recovery and visual review')
    parser.add_argument('--contact-motion',action='store_true',
                        help='Expose panel geometry, motion previews, short slides and hinge sweeps')
    parser.add_argument('--precision-motion',action='store_true',
                        help='Restore relative and waypoint motion, measured history and paired stall images')
    parser.add_argument('--protect-placements',action='store_true',
                        help='Allow precise motion to guard model-marked stationary objects')
    args = parser.parse_args(argv)
    if (args.fast or args.initial_detail) and not args.shared_harness:
        parser.error('--fast and --initial-detail require --shared-harness')
    if args.precision_motion:
        if not args.contact_motion:
            parser.error('--precision-motion requires --contact-motion')
        args.motion_diagnostics = True
    if args.protect_placements and not args.precision_motion:
        parser.error('--protect-placements requires --precision-motion')
    if args.contact_motion and not args.review_actions:
        parser.error('--contact-motion requires --review-actions')
    if args.review_actions and (not args.shared_harness or not args.adaptive_motion):
        parser.error('--review-actions requires --shared-harness and --adaptive-motion')
    if args.shared_harness:
        if args.paired_cells or args.duplex or args.planar or args.from_stall:
            parser.error('Choose a single execution loop')
        args.dual_rgb = args.trajectory_motion = True
        args.memory_mode = 'M3'
        host.CARD_IMAGES = ('agentview.png','wrist.png')
        args.pixel_to_3d = args.pixel_to_3d or args.aligned_depth or bool(args.agentview_fit)
    if args.motion_budget_hint and not args.paired_cells:
        parser.error("--motion-budget-hint requires --paired-cells")
    if args.stall_recovery_hint and not args.paired_cells:
        parser.error("--stall-recovery-hint requires --paired-cells")
    if args.confirm_open and not args.paired_cells:
        parser.error("--confirm-open requires --paired-cells")
    if (args.world_marks or args.dry_run_moves) and not args.paired_cells:
        parser.error("--world-marks and --dry-run-moves require --paired-cells")
    if (args.advisor_model or args.critic_model) and not args.paired_cells:
        parser.error("--advisor-model and --critic-model require --paired-cells")
    if args.critic_model and (args.advisor_model or args.async_advisor):
        parser.error("--critic-model runs independently of the planning advisor")
    if args.async_advisor and not args.advisor_model:
        parser.error("--async-advisor requires --advisor-model")
    if fixed_camera is not None:
        if not (args.paired_cells or args.shared_harness) or args.agentview_fit:
            parser.error("a saved camera requires paired Cells or shared mode without a new fit")
        args.pixel_to_3d = True
    if args.mirror_agentview and not args.paired_cells:
        parser.error("--mirror-agentview requires --paired-cells")
    observations = None
    advisor = None
    if args.paired_cells:
        from simpleharness.core.cells import CellObservations
        observations = CellObservations(stall_recovery_hint=args.stall_recovery_hint)
        args.body_description = args.embodiment = True
        # Select the same raster as the saved frames used for pixel_to_3d.
        host.CARD_IMAGES = ("agentview.png", "wrist.png")
    if (args.no_prefetch or args.no_stream) and not args.duplex:
        parser.error("--no-stream and --no-prefetch require --duplex")
    if args.duplex or args.paired_cells:
        if args.from_stall or args.planar or args.adaptive_memory or args.recovery_birdview:
            parser.error("paired Cells and duplex expect a fresh dual-view episode with transition memory")
        if args.turns <= 0 or args.seconds <= 0:
            parser.error("paired Cells and duplex require positive time and turn budgets")
        args.memory_mode = "M3"
        args.dual_rgb = args.trajectory_motion = args.segment_cells = True
        args.motion_diagnostics = True
    if (args.wrist_mount is not None) != (args.wrist_rig is not None):
        parser.error("supply --wrist-mount and --wrist-rig together")
    if args.wrist_mount and not args.agentview_fit and fixed_camera is None:
        parser.error("--wrist-mount requires --agentview-fit")
    if (args.agentview_intrinsics or args.agentview_checks) and not args.agentview_fit:
        parser.error("--agentview-intrinsics and --agentview-checks require --agentview-fit")
    if args.agentview_fit:
        args.dual_rgb = args.pixel_to_3d = True
    if args.curobo_transport and not (args.curobo and args.wrist_mount):
        parser.error("--curobo-transport requires --curobo and a calibrated wrist mount")
    planner = None
    if args.curobo:
        if not (args.paired_cells and args.pixel_to_3d):
            parser.error("--curobo requires --paired-cells and calibrated depth")
        from simpleharness.adapters.libero.panda_planner import PandaPlanner
        from simpleharness.manipulation.planning import IsolatedCuRobo
        planner = PandaPlanner(IsolatedCuRobo(args.curobo, device=args.cuda_device),
                               keep_in_view=args.curobo_transport, split_turns=args.curobo_transport,
                               compensate_retraction=args.curobo_transport)
    if args.pixel_to_3d:
        args.aligned_depth = True
    if (args.motion_diagnostics or args.embodiment or args.adaptive_memory or args.recovery_birdview) and (
            args.from_stall or args.planar):
        parser.error("diagnostic, knowledge and recovery options require a fresh episode")
    if args.recovery_birdview and not args.adaptive_memory:
        parser.error("--recovery-birdview requires --adaptive-memory")
    if args.adaptive_memory and args.memory_mode == "M1":
        parser.error("--adaptive-memory requires M2 or M3")
    if args.layout_hint and not (args.paired_cells and args.pixel_to_3d and args.aligned_depth):
        parser.error("--layout-hint requires --paired-cells and calibrated pixel_to_3d")
    if args.region_measure and not (args.paired_cells and args.pixel_to_3d):
        parser.error("--region-measure requires --paired-cells and a camera fit or --pixel-to-3d")
    if args.world_marks and not args.pixel_to_3d:
        parser.error("--world-marks requires a camera fit or --pixel-to-3d")
    feedback = dict(enable_heightmap=not args.no_heightmap, world_marks=args.world_marks,
                    dry_run_moves=args.dry_run_moves, region_measure=args.region_measure,
                    motion_diagnostics=args.motion_diagnostics, adaptive_memory=args.adaptive_memory,
                    recovery_birdview=args.recovery_birdview, pixel_to_3d=args.pixel_to_3d)
    if args.aligned_depth and (args.planar or args.from_stall):
        parser.error("--aligned-depth requires a fresh RGB episode")
    if args.robot_model and (args.planar or args.from_stall):
        parser.error("--robot-model requires a fresh RGB episode")
    if args.dual_rgb and (args.planar or args.from_stall):
        parser.error("--dual-rgb requires a fresh RGB episode")
    if args.trajectory_motion or args.segment_cells:
        args.adaptive_motion = True
    if args.motion_diagnostics and not args.adaptive_motion:
        parser.error("--motion-diagnostics requires adaptive motion in M3")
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
    if args.shared_harness and cell.libero_type != 'pro':
        parser.error('The shared LIBERO adapter expects LIBERO-Pro')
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
            mode = "--rgbd-server" if args.aligned_depth else "--rgb-server"
            cmd[1:2] = [str(env_entry or Path(__file__).resolve()), mode]
        return spawn(**kwargs)

    def validate_start(card):
        expected = ["agentview", "wrist"] if args.dual_rgb else ["wrist"]
        if [k.removesuffix(".png") for k in card.images] != expected:
            raise RuntimeError(f"expected initial RGB cameras in order {expected}")
        if check_start is not None:
            check_start(card)

    def build_prompt(arm, card, **kwargs):
        validate_start(card)
        text = prompt(card.task_language, steps=budget, turns=args.turns, seconds=args.seconds,
                      encourage_loop=args.encourage_loop, adaptive_motion=args.adaptive_motion,
                      describe_body=args.body_description, dual_rgb=args.dual_rgb,
                      segment_cells=args.segment_cells, robot_model=args.robot_model,
                      aligned_depth=args.aligned_depth, embodiment=args.embodiment,
                      agentview_only=fixed is not None and wrist is None,
                      six_dof=args.trajectory_motion, paired_cells=args.paired_cells,
                      mirror_agentview=args.mirror_agentview, show_motion_budget=args.motion_budget_hint,
                      layout_hint=args.layout_hint, **feedback)
        if args.curobo_transport:
            text += ("\nTransport mode overrides the optional motion shortcuts. Use stationary robo.gripper "
                     "for all grip changes. Open-gripper motions use the ordinary controller. "
                     "After closing, verify t.holding and lift straight up once in clear space with "
                     "robo.move(delta=[0,0,dz]), 0.06 to 0.20 m, without turning. Inspect both views. "
                     "All later carrying moves use depth-based collision planning. Use single goals without via. "
                     "A rejected move sends zero steps. Read t.error and inspect the images before choosing a "
                     "different goal in a new Cell. Never repeat a rejected goal unchanged. "
                     "Use short transfers (about 0.10 to 0.15 m) and keep the object in the fixed view. "
                     "Move above nearby obstacles with clearance before crossing them. Do not close twice. "
                     "A stalled carry stops further transport until a new grasp. "
                     "Release only at a supported placement. Dry runs check endpoint IK only.")
        elif planner is not None:
            text += ("\nExperimental free-space planning only. Move with an open empty gripper. "
                     "Carrying, moving grip and via are unsupported. Dry runs check endpoint IK only.")
        if observations is not None:
            if observations.initial is None:
                raise RuntimeError("host did not initialize the paired Cell toolkit")
            text += "\nInitial observation\n" + json.dumps(observations.initial, allow_nan=False)
            if advisor is not None:
                images = tuple(Path(path).read_bytes() for path in card.images.values())
                hint = CRITIC_HINT if args.critic_model else ASYNC_HINT if args.async_advisor else EXECUTOR_HINT
                text += hint + advisor.initial(card.task_language, observations.initial, images)
        return text

    # One fresh process and workspace per episode. Install hooks before tool registration.
    fixed = fixed_camera
    wrist = None
    if args.wrist_mount:
        from simpleharness.perception.wrist_calibration import WristMount
        wrist = WristMount.load(args.wrist_mount, args.wrist_rig)
    if args.agentview_fit:
        from tools.calibrate_rgb import from_capture
        fixed = from_capture(args.agentview_fit, intrinsics_path=args.agentview_intrinsics,
                             checks_folder=args.agentview_checks).camera
    args.output.mkdir(parents=True, exist_ok=False)
    robot_spec.ProcessDaemon = daemon
    joints = install_recorder(tools, dual_rgb=args.dual_rgb, aligned_depth=args.aligned_depth,
                              mirror_agentview=args.mirror_agentview,
                              pixel_to_3d=args.pixel_to_3d, fixed_agentview=fixed, wrist_mount=wrist)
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
                                      describe_body=args.body_description, trajectory_motion=args.trajectory_motion,
                                      robot_model=args.robot_model, aligned_depth=args.aligned_depth,
                                      cell_observations=observations, confirm_open=args.confirm_open or args.review_actions,
                                      aperture_control=args.review_actions,
                                      planner=planner, transport=args.curobo_transport, **feedback)
        play.build_prompt = build_prompt
    if args.boot_only:
        toolkit, daemons = host.boot(cell, args.output, env_only=True, rpent_root=args.rpent_root)
        try:
            card = host.dump_card(toolkit, cell, args.output)
            if args.paired_cells:
                from pyrualean.libero import LiberoRobot
                robot = LiberoRobot(play._make_backend(host, toolkit), ledger=play.Ledger(), primitives="no-vla")
                workspace = args.output / "workspace"
                workspace.mkdir()
                arm = play.ArmToolkit(robot, arm="cells", workspace=workspace, max_turns=args.turns,
                                      images="none", feedback="pure")
                if {s["name"] for s in arm.get_tools_spec()} != {"python", "finish"}:
                    raise RuntimeError("unexpected native tools")
            text = build_prompt("cells", card)
            (args.output / "prompt.txt").write_text(text, encoding="utf-8")
            print(json.dumps({"task": card.task_language, "images": list(card.images),
                              "arm_joints": len(joints(0) or [])}))
        finally:
            stop_all(toolkit, daemons)
        return

    if args.shared_harness:
        from simpleharness.adapters.libero.policy import run_episode
        source = 'checked_fit' if fixed is not None else ('simulator' if args.pixel_to_3d else 'rgb_only')
        print(json.dumps(run_episode(play,host,cell,args,budget,source,codex_bin,
                                     validate_start=validate_start,codex_home=codex_home)))
        return
    if args.duplex:
        from tools.duplex_libero import run_episode
        result = run_episode(play, host, cell, args, build_prompt)
        print(json.dumps(result))
        if result["status"] != "completed":
            raise SystemExit(1)
        return

    original_argv = play._codex_argv

    def cells_only(*a, **kw):
        argv = original_argv(*a, **kw)
        tier = ["-c", 'service_tier="default"'] if args.paired_cells else []
        return [*argv[:-1], *tier, "--disable", "apps", "--disable", "shell_tool", "--disable", "image_generation",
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
    if args.advisor_model or args.critic_model:
        from pyrualean.arms import _to_png
        from simpleharness.core.advisor import (ADVISOR_PROMPT, ASYNC_HINT, EXECUTOR_HINT,
                                           AsyncCellAdvisor, CellAdvisor, AsyncCritic, CRITIC_PROMPT, CRITIC_HINT)
        from simpleharness.core.codex_stream import CodexPlanner

        advisor_planner = CodexPlanner(CRITIC_PROMPT if args.critic_model else ADVISOR_PROMPT,
                               args.output / "advisor", args.critic_model or args.advisor_model,
                               play._agent_environment(codex_home=codex_home, api_key_env=None),
                               binary=codex_bin, config=(*advisor_config, 'service_tier="default"'))
        advisor_cls = AsyncCritic if args.critic_model else AsyncCellAdvisor if args.async_advisor else CellAdvisor
        advisor = advisor_cls(advisor_planner, args.output, _to_png)
        observations.advisor = advisor
    try:
        result = play.play_episode(cell, args.output, arm="cells", model=args.model, reasoning_effort="high",
                                   max_turns=args.turns, budget_s=args.seconds, max_attempts=1, guides=False,
                                   codex_bin=codex_bin, codex_home=codex_home,
                                   robot="libero", primitives="no-vla", rpent_root=args.rpent_root,
                                   boot_options={"env_only": True}, images="none", feedback="pure")
    finally:
        if advisor is not None:
            advisor.close()
    if advisor is not None:
        timing = advisor.timing(result.get("policy_wall_s"))
        (args.output / "advisor_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(json.dumps(timing))
    print(json.dumps({k: result.get(k) for k in ("status", "environment_success", "env_steps_total", "error")}))
    if result.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] in (["--rgb-server"], ["--rgbd-server"]):
        mode = sys.argv.pop(1)
        from robots.libero import env_server

        configure_depth(env_server, mode == "--rgbd-server")
        env_server.main()
    else:
        main()
