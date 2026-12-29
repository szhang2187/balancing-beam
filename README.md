# Balancing Beam: Reinforcement Learning in Custom Physics Worlds

A Soft Actor-Critic (SAC) agent that learns to balance in three physics simulations, from a simple cart and pole to a humanoid on a rolling ball. Built with TensorFlow and custom 2D environments in pymunk.

## Results

| | Cartpole | Standing humanoid | Humanoid on a ball |
| --- | --- | --- | --- |
| **Environment** | <img src="images/img-cartpole.png" width="200"> | <img src="images/img-standing.png" width="200"> | <img src="images/img-balance-ball.png" width="200"> |
| **Training score** | <img src="images/cartpole-train.png" width="240"> | <img src="images/standing-train.png" width="240"> | <img src="images/balance-ball-train.png" width="240"> |
| **Episodes trained** | about 450 | about 2,400 | about 15,500 |
| **Outcome** | Solved | Solved | Partly solved |
| **Demo** | [Video](https://youtube.com/watch?v=eHJqaPvVSGI) | [Video](https://youtube.com/watch?v=Lvtsslv9ux8) | [Video](https://youtube.com/watch?v=h28sDsKbmcc) |

**Progress over training:** [standing humanoid](https://youtube.com/watch?v=nT_BC6-7i3I) · [humanoid on a ball](https://youtube.com/watch?v=730dFGZgQ8o)

**What I learned:** the reward was a constant 1 for every step the agent stayed up, so it found strange solutions. The standing humanoid holds an odd pose, and the ball humanoid learned to sit instead of stand. A reward for good posture would be the next thing to try.

## Environments

| | Cartpole | Standing humanoid | Humanoid on a ball |
| --- | --- | --- | --- |
| **State size** | 4 | 30 | 60 |
| **Action size** | 1 | 4 | 8 |
| **Ends when** | The pole tips or the cart leaves the track | The torso drops too low | The plank or torso tips, or the torso or ball moves too far |

## Run it

```bash
pip install tensorflow tensorflow-probability pymunk pygame opencv-python numpy matplotlib
python main.py --env_name CartpoleEnvironment
```

`--env_name` is required. The names must match the code exactly, including its spelling:

- `CartpoleEnvironment`
- `HumaniodStandingEnvironment`
- `BollaRollaEnvironment` (humanoid on a ball)

Add `--recover` to continue from the last save. Models are saved every 500 episodes. To try the environments by hand, run `python test_environment.py`.

## Code

| Path | Contents |
| --- | --- |
| `agent/agent.py` | SAC agent: action selection, learning updates, saving and loading |
| `agent/networks.py` | Actor, twin-critic and value networks |
| `agent/buffer.py` | Replay buffer |
| `environment/environment.py` | Base class for physics, rendering and recording |
| `environment/*_environment.py` | The three environments |
| `main.py` | Training loop |
