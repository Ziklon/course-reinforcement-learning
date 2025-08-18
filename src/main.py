import argparse
from helper import reset_env, step_env
from qlearning_agent import QLearningAgent
import gymnasium as gym
import numpy as np
import math
import pickle


def train_qlearning(num_episodes=3000):
    ENV = "LunarLander-v3"         # versión recomendada
    env = gym.make(ENV)

    # Definir bounds recortados (igual que antes)
    bounds = list(zip(env.observation_space.low, env.observation_space.high))
    bounds[0] = (-1.0, 1.0)
    bounds[1] = (-1.0, 1.5)
    bounds[2] = (-2.0, 2.0)
    bounds[3] = (-2.0, 2.0)
    bounds[4] = (-math.pi, math.pi)
    bounds[5] = (-2.0, 2.0)

    agent = QLearningAgent(env.action_space, bounds,
                           alpha=0.1, gamma=0.99,
                           epsilon=1.0, epsilon_decay=0.999, epsilon_min=0.01)

    rewards, moving_avg = [], []

    for ep in range(1, num_episodes + 1):
        state = reset_env(env, seed=ep)
        total_r = 0
        done    = False

        while not done:
            a = agent.choose_action(state)
            nxt, r, done, _ = step_env(env, a)
            agent.update(state, a, r, nxt)
            state   = nxt
            total_r += r

        agent.decay_epsilon()
        rewards.append(total_r)
        moving_avg.append(np.mean(rewards[-100:]))

        if ep % 100 == 0:
            print(f"Ep {ep:4d} | avg100 = {moving_avg[-1]:6.1f} | ε = {agent.epsilon:.3f}")

    env.close()
    return agent, rewards, moving_avg

def eval_agent():
    print("Evaluating agent...")
    # Add your evaluation logic here
    print("Evaluation complete!")

def main():
    parser = argparse.ArgumentParser(description="Q-Learning Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Training command
    train_parser = subparsers.add_parser("train", help="Train the Q-Learning agent")
    train_parser.add_argument("--num_episodes", type=int, default=6000, help="Number of episodes to train for")

    # Evaluation command
    eval_parser = subparsers.add_parser("eval", help="Evaluate the trained agent")

    args = parser.parse_args()

    if args.command == "train":
        print("Training Q-Learning agent...")
        trained_agent, R, MA = train_qlearning(num_episodes=args.num_episodes)
        FILE_PATH = 'trained_agent_Qlearning6k.pkl'
        with open(FILE_PATH, 'wb') as f:
            pickle.dump({
                'q_weights': trained_agent.q_weights,
                'tile_coder': {
                    'num_tilings': trained_agent.tile_coder.num_tilings,
                    'tiles_per_dim': trained_agent.tile_coder.tiles_per_dim.tolist(),
                    'state_bounds': trained_agent.tile_coder.state_bounds.tolist(),
                    'offsets': trained_agent.tile_coder.offsets.tolist(),
                },
                'hyperparams': {
                    'alpha': trained_agent.alpha,
                    'gamma': trained_agent.gamma,
                    'epsilon': trained_agent.epsilon,
                    'epsilon_decay': trained_agent.epsilon_decay,
                    'epsilon_min': trained_agent.epsilon_min,
                }
            }, f)
        print(f"✅ Agente guardado en «{FILE_PATH}»")
        print("Training complete!")
    elif args.command == "eval":
        eval_agent()


if __name__ == "__main__":
    main()
