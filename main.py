from environment.custom_env import MaternRouteEnv


def main() -> None:
    env = MaternRouteEnv()
    observation, info = env.reset(seed=7)
    print("Hamse_Jama_rl_summative environment ready")
    print(f"Observation shape: {observation.shape}")
    print(f"Valid actions: {info['action_mask'].nonzero()[0].tolist()}")
    env.close()


if __name__ == "__main__":
    main()
