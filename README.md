## 1) Isaac Lab 설치

https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html
Recommended style로 저는 설치했습니다

이미 isaaclab이 깔아져 있다면
conda 환경에서는
```bash
python -m pip install -e source/frankaIsaaclab
```
conda 환경이 아니라면 python 대신 PATH_TO_isaaclab.sh|bat -p을 사용하면 됩니다

## 2) Stack 실행 

**Training**
```bash
python scripts/skrl/train.py --task=Stack-2Cubes-v0
```

**Playing**
```bash
python scripts/skrl/train.py --task=Stack-2Cubes-v0
```

**Options example**
```bash
python scripts/skrl/train.py --task=Stack-2Cubes-v0 --num_envs=64 --headless
```
num_envs 로 환경수를 조절하고 headless로 ui 없이 학습을 진행합니다

**Testing**

일반적으로
```bash
python scripts/skrl/play.py --task=Stack-2Cubes-v0 --checkpoint=<path_to_checkpoint>/best_agent.pt --num_envs=1
```
success와 fail의 경우

success
```bash
python scripts/skrl/play.py --task=Stack-2Cubes-v0 --checkpoint logs/skrl/franka_stack_2cubes/success_ppo_torch/checkpoints/best_agent.pt --num_envs 1
```

fail
```bash
python scripts/skrl/play.py --task=Stack-2Cubes-v0 --checkpoint logs/skrl/franka_stack_2cubes/fail_ppo_torch/checkpoints/best_agent.pt --num_envs 1
```

마지막으로 tensor을 통해 monitor

```bash
tensorboard --logdir logs
```
