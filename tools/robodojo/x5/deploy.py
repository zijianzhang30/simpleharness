"""Single-layout XPolicyLab client for SimpleHarness joint actions."""
import os


def eval_one_episode(TASK_ENV, model_client):
    env = TASK_ENV
    layout = int(env.env_seeds[0])
    if int(env.num_envs) != 1 or layout != int(os.environ['SH_LAYOUT']):
        raise ValueError('Unexpected layout or environment count')
    model_client.call(func_name='reset')
    while not env.is_episode_end():
        obs = env.get_obs()
        obs['additional_info'] = dict(obs.get('additional_info') or {},
                                      sh_step=int(env.take_action_cnt[0]), sh_limit=int(env.step_lim))
        model_client.call(func_name='update_obs', obs=obs)
        actions = model_client.call(func_name='get_action')
        while actions == 'pending':
            actions = model_client.call(func_name='get_action')
        if not actions:
            # Request RoboDojo's own final_check for early policy termination.
            env.success[0] = False
            if not env.is_episode_end():
                raise RuntimeError('Native termination failed')
            break
        action, = actions
        env.take_action(action)
    model_client.call(func_name='trial_end', obs=dict(step=int(env.take_action_cnt[0]),
                      step_limit=int(env.step_lim), layout=layout, success=bool(env.success[0])))
