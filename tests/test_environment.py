import numpy as np

from environment.custom_env import EnvironmentConfig, MaternRouteEnv


def test_reset_observation_and_mask_are_well_formed_and_seeded():
    env = MaternRouteEnv()
    first_obs, first_info = env.reset(seed=19)
    second_obs, second_info = env.reset(seed=19)

    assert env.observation_space.contains(first_obs)
    assert first_obs.shape == (80,)
    assert first_info["action_mask"].shape == (25,)
    assert first_info["action_mask"][0] == 1
    np.testing.assert_array_equal(first_obs, second_obs)
    np.testing.assert_array_equal(first_info["action_mask"], second_info["action_mask"])


def test_valid_dispatch_reserves_bed_and_uses_ambulance():
    env = MaternRouteEnv()
    _, info = env.reset(seed=19)
    action = next(action for action in np.flatnonzero(info["action_mask"]) if action != 0)
    _, _, terminated, truncated, result = env.step(int(action))

    _, hospital, ambulance = env._decode_action(int(action))
    assert not terminated and not truncated
    assert result["dispatched"]
    assert result["reserved_beds"][hospital] == 1
    assert not env._ambulances[ambulance]["available"]
    assert result["action_mask"][0] == 1


def test_invalid_action_falls_back_with_penalty():
    env = MaternRouteEnv()
    env.reset(seed=3)
    _, reward, terminated, truncated, info = env.step(24)

    assert reward <= -1.0
    assert not terminated and not truncated
    assert not info["dispatched"]


def test_time_limit_marks_waiting_referral_unresolved():
    config = EnvironmentConfig(episode_steps=1, arrival_probability=0.0)
    env = MaternRouteEnv(config)
    env.reset(seed=4)
    _, _, terminated, truncated, info = env.step(0)

    assert not terminated
    assert truncated
    assert info["unresolved_referrals"] == 1


def test_invalid_configuration_is_rejected():
    try:
        MaternRouteEnv(EnvironmentConfig(arrival_probability=1.5))
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range arrival probability should be rejected")


def test_scheduled_ambulance_outage_is_reflected_in_action_mask():
    env = MaternRouteEnv(EnvironmentConfig(ambulance_outage=(0, 0, 5)))
    _, info = env.reset(seed=19)

    allocations = [int(action) for action in np.flatnonzero(info["action_mask"]) if action]
    assert allocations
    assert all(env._decode_action(action)[2] == 1 for action in allocations)


def test_hospital_capacity_outage_masks_that_destination():
    env = MaternRouteEnv(EnvironmentConfig(hospital_capacity_outage=(2, 5, 0, 10)))
    _, info = env.reset(seed=19)

    hospital_two_actions = [action for action in range(1, 25) if env._decode_action(action)[1] == 2]
    assert not any(info["action_mask"][action] for action in hospital_two_actions)


def test_snapshot_contains_json_friendly_network_state():
    env = MaternRouteEnv()
    env.reset(seed=9)
    snapshot = env.snapshot()

    assert snapshot["step"] == 0
    assert len(snapshot["hospitals"]) == 3
    assert len(snapshot["ambulances"]) == 2
    assert snapshot["patients"][0]["status"] == "waiting"
    assert snapshot["patients"][0]["requirements"]


def test_transit_time_has_per_step_reward_cost():
    env = MaternRouteEnv(EnvironmentConfig(arrival_probability=0.0))
    _, info = env.reset(seed=19)
    action = next(int(action) for action in np.flatnonzero(info["action_mask"]) if action)
    env.step(action)

    _, reward, _, _, _ = env.step(0)

    assert reward == -0.02
