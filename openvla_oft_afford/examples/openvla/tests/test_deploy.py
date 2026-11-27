from types import SimpleNamespace

import deploy_policy
import numpy as np

from openvla.runtime import OpenVLAPolicy


def test_robotwin_adapter_rgb_state_instruction_and_action_order():
    received = {}
    commands = []
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    image[..., 0] = 255
    state = np.arange(14, dtype=np.float32)

    def predict(img, instruction, joints):
        received.update(image=np.array(img), instruction=instruction, state=joints)
        return np.stack([state, state + 1, state + 2])

    model = SimpleNamespace(predict=predict, execute_steps=2)
    environment = SimpleNamespace(get_instruction=lambda: "beat the block", take_action=commands.append)
    obs = {
        "observation": {"head_camera": {"rgb": image}},
        "joint_action": {"vector": state},
    }
    deploy_policy.eval(environment, model, obs)
    np.testing.assert_array_equal(received["image"], image)
    np.testing.assert_array_equal(received["state"], state)
    assert received["instruction"] == "beat the block"
    assert len(commands) == 2
    np.testing.assert_array_equal(commands[1], state + 1)


def test_existing_websocket_observation_contract():
    policy = OpenVLAPolicy.__new__(OpenVLAPolicy)
    captured = {}

    def predict(image, instruction, state):
        captured.update(image=np.asarray(image), instruction=instruction, state=state)
        return np.zeros((1, 14), dtype=np.float32)

    policy.predict = predict
    image = np.zeros((3, 8, 12), dtype=np.uint8)
    image[0] = 255
    result = policy.infer({"images": {"cam_high": image}, "state": np.zeros(14), "prompt": "beat block"})
    assert result["actions"].shape == (1, 14)
    assert captured["image"][0, 0].tolist() == [255, 0, 0]
