"""params.py 테스트. 계수는 모두 임의로 만든 가짜 값이다."""
import json

import numpy as np
import pytest

from analog_rc.params import load_params


def fake_json():
    return {
        "units": {"current": "A", "delta_current": "A"},
        "models": [
            {"voltage_V": 3.0, "coefficients": [2e-6, -0.25, 1e4],
             "measured_I_prev_range": [0.0, 6e-6]},
            {"voltage_V": 2.0, "coefficients": [1e-6, -0.5],
             "measured_I_prev_range": [1e-6, 4e-6]},
        ],
    }


def write(tmp_path, data):
    path = tmp_path / "fake.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_missing_file_explains_reason(tmp_path):
    with pytest.raises(FileNotFoundError, match="비공개"):
        load_params(tmp_path / "none.json")


def test_keeps_original_and_converts_to_uA(tmp_path):
    p = load_params(write(tmp_path, fake_json()))
    np.testing.assert_array_equal(p.knots_V, [2.0, 3.0])
    np.testing.assert_array_equal(p.coefficients_A, [[1e-6, -0.5, 0.0], [2e-6, -0.25, 1e4]])
    np.testing.assert_allclose(p.coefficients_uA, [[1.0, -0.5, 0.0], [2.0, -0.25, 0.01]])
    np.testing.assert_allclose(p.measured_range_uA, [[1.0, 4.0], [0.0, 6.0]])


def test_wrong_unit_is_rejected(tmp_path):
    data = fake_json()
    data["units"]["current"] = "uA"
    with pytest.raises(ValueError, match="단위"):
        load_params(write(tmp_path, data))


def test_missing_field_is_rejected(tmp_path):
    data = fake_json()
    del data["models"][0]["measured_I_prev_range"]
    with pytest.raises(ValueError, match="measured_I_prev_range"):
        load_params(write(tmp_path, data))
