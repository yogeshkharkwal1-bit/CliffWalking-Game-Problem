# CliffWalking Game Problem - SARSA Implementation

## Overview

This repository contains a reinforcement learning implementation of the CliffWalking game problem using the SARSA algorithm. The CliffWalking environment is a classic grid-world problem where an agent must navigate from a start position to a goal position while avoiding falling off a cliff.

## Problem Description

The CliffWalking environment consists of a 4x12 grid world:
- The agent starts at position (3,0) (bottom-left corner)
- The goal is at position (3,11) (bottom-right corner)
- Positions (3,1) through (3,10) are the "cliff" - stepping on these results in a large negative reward (-100) and resets the agent to the start
- All other positions are safe
- Actions: 0=Up, 1=Right, 2=Down, 3=Left
- Rewards: -1 for each step, -100 for falling off cliff, 0 for reaching goal

## Implementation Details

### SARSA Algorithm

The code implements the SARSA (State-Action-Reward-State-Action) on-policy temporal difference learning algorithm.

**SARSA Update Rule:**
```
Q(s,a) = Q(s,a) + α[R + γQ(s',a') - Q(s,a)]
```

### Key Components

1. **Environment Setup**
   - Uses Gymnasium's CliffWalking-v0 environment
   - 48 states (4x12 grid) and 4 actions

2. **Parameters**
   - `gamma = 0.99`: Discount factor for future rewards
   - `alpha = 0.5`: Learning rate
   - `epsilon = 0.1`: Exploration rate for epsilon-greedy policy
   - `episodes = 500`: Number of training episodes

3. **Q-Table**
   - Initialized as zeros: `Q = np.zeros((48,4))`
   - Stores state-action values

4. **Epsilon-Greedy Policy**
   - With probability ε: Choose random action (exploration)
   - With probability 1-ε: Choose action with highest Q-value (exploitation)

### Training Process

- For each episode:
  - Reset environment
  - Choose initial action using epsilon-greedy
  - While episode not done:
    - Take action, observe reward and next state
    - Choose next action using epsilon-greedy
    - Update Q-value using SARSA formula
    - Move to next state/action
- Every 100 episodes, render the environment to visualize progress
- Print episode number, total reward, and episode length

### Testing

After training, the agent is tested using the learned policy:
- Always choose the action with highest Q-value (greedy policy)
- No exploration during testing
- Environment is rendered to show the optimal path

## Files

- `Sarsa.ipynb`: Jupyter notebook containing the complete SARSA implementation
- `readme.md`: This documentation file

## Dependencies

- gymnasium
- numpy
- random (built-in)

## How to Run

1. Install dependencies:
   ```bash
   pip install gymnasium numpy
   ```

2. Open `Sarsa.ipynb` in Jupyter notebook

3. Run all cells to train the agent and see the results

## Results

The agent learns to navigate the cliff safely, taking the long way around the top of the grid rather than risking the cliff. The optimal policy avoids the cliff entirely, resulting in a path that goes up to the top row and then right to the goal.

## Notes

- The environment renders every 100 episodes during training to show learning progress
- Training for 500 episodes typically results in a well-learned policy
- The final test run demonstrates the learned optimal behavior