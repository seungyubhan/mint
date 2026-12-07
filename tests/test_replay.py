import numpy as np

from mint.replay import FrameStackReplayBuffer, ReplayBuffer


def _fill(buf, n):
    for t in range(n):
        buf.add(np.full(2, t), np.zeros(1), float(t), np.full(2, t + 1), False, False)


def test_windows_are_consecutive():
    buf = ReplayBuffer(100, (2,), (1,))
    _fill(buf, 50)
    b = buf.sample(32, seq_len=5)
    r = b.reward.numpy()
    assert np.all(np.diff(r, axis=1) == 1)


def test_windows_never_cross_write_pointer():
    buf = ReplayBuffer(20, (2,), (1,))
    _fill(buf, 57)  # wrapped; newest step is 56, oldest is 37
    r = buf.sample(1000, seq_len=4).reward.numpy()
    assert np.all(np.diff(r, axis=1) == 1)
    assert r.min() >= 37 and r.max() <= 56


def test_frame_stack_zero_pads_before_episode_start():
    buf = FrameStackReplayBuffer(50, (2, 2), stack=4)
    for t in range(10):
        end = t == 4  # episode ends at step 4; step 5 starts a new one
        buf.add(
            np.full((2, 2), t + 1, np.uint8), 0, 0.0, np.full((2, 2), t + 2, np.uint8), end, end
        )
    buf._window_indices = lambda *a, **k: np.array([[6]])
    obs = buf.sample(1, seq_len=1).obs.numpy()[0, 0, :, 0, 0]
    # stack for step 6 = frames of steps 3..6; steps 3, 4 belong to the previous episode
    assert obs.tolist() == [0, 0, 6, 7]


def test_frame_stacks_match_online_stacking():
    """obs / next_obs stacks equal what the agent sees with zero-padded online stacking."""
    from collections import deque

    rng = np.random.default_rng(0)
    buf = FrameStackReplayBuffer(500, (1, 1), stack=4)
    seen_obs, seen_next = [], []
    frame, stack = 1, deque(maxlen=4)
    for _ in range(40):  # episodes of random length
        stack.extend([0, 0, 0, frame])
        for t in range(int(rng.integers(1, 7))):
            nxt = frame + 1
            done = t == 5 or rng.random() < 0.3
            cur = list(stack)
            stack.append(nxt)
            buf.add(
                np.full((1, 1), frame, np.uint8), 0, 0.0, np.full((1, 1), nxt, np.uint8), done, done
            )
            seen_obs.append(cur)
            seen_next.append(list(stack))
            frame = nxt + 1 if done else nxt
            if done:
                break
        else:
            buf.done[(buf.idx - 1) % buf.capacity] = 1.0
            buf.episode_end[(buf.idx - 1) % buf.capacity] = 1.0
            frame += 1
    idx = np.arange(3, buf.size)[:, None]
    buf._window_indices = lambda *a, **k: idx
    b = buf.sample(len(idx))
    assert b.obs.numpy()[:, 0, :, 0, 0].tolist() == seen_obs[3:]
    assert b.next_obs.numpy()[:, 0, :, 0, 0].tolist() == seen_next[3:]
