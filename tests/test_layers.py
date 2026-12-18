"""Strati di una rete (``models.layer_specs``): calcolati dalle shape reali, somma dei parametri = parametri."""
import pytest

from app import models, pipeline
from app.models import KINDS, build_model, layer_specs


def shapes_of(kind, n_in, enc1=25, enc2=25):
    model = build_model(kind, enc1, enc2, n_in)
    state = model.state_dict()
    return {k: tuple(v.shape) for k, v in state.items()}, sum(v.numel() for v in state.values())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n_in", [29, 87])
def test_layer_params_sum_to_total_parameters(kind, n_in):
    shapes, total = shapes_of(kind, n_in)
    layers = layer_specs(kind, shapes, n_in)
    assert layers[0]["kind"] == "input" and layers[-1]["kind"] == "output"
    assert sum(layer["params"] for layer in layers) == total
    assert all({"name", "kind", "label", "units", "shape", "params"} <= set(layer) for layer in layers)


@pytest.mark.parametrize("kind, n_in, expected", [
    ("multilayer", 29, 828), ("multilayer", 87, 2278), ("delays", 29, 533), ("delays", 87, 1113),
    ("cnn", 29, 9163), ("lstm", 29, 32028), ("lstm", 87, 49428)])
def test_known_parameter_counts(kind, n_in, expected):
    shapes, total = shapes_of(kind, n_in)
    assert total == expected == sum(layer["params"] for layer in layer_specs(kind, shapes, n_in))


def test_autoencoder_sums():
    for n_in, e1, e2, expected in [(29, 20, 10, 1672), (87, 25, 25, 5840)]:
        shapes, total = shapes_of("autoencoder", n_in, e1, e2)
        assert total == expected == sum(layer["params"] for layer in layer_specs("autoencoder", shapes, n_in))


def test_multilayer_layers():
    shapes, _ = shapes_of("multilayer", 87)
    assert layer_specs("multilayer", shapes, 87) == [
        {"name": "input", "kind": "input", "label": "Input", "units": 87, "shape": [87], "params": 0},
        {"name": "hidden", "kind": "dense", "label": "Hidden", "units": 25, "shape": [25],
         "activation": "sigmoid", "params": 2200},
        {"name": "output", "kind": "output", "label": "Output", "units": 3, "shape": [3],
         "activation": "linear", "params": 78}]


def test_delays_layers_have_recurrent_with_delays():
    shapes, _ = shapes_of("delays", 29)
    inp, rec, out = layer_specs("delays", shapes, 29)
    assert (rec["kind"], rec["units"], rec["delays"], rec["params"]) == ("recurrent", 10, [1, 2], 500)
    assert rec["activation"] == "sigmoid" and out["activation"] == "linear" and out["params"] == 33


def test_cnn_layers_follow_the_spec():
    shapes, _ = shapes_of("cnn", 29)
    inp, conv, pool, flat, out = layer_specs("cnn", shapes, 29)
    assert inp["shape"] == [1, 29, 29]
    assert (conv["kind"], conv["shape"], conv["activation"], conv["kernel"], conv["params"]) == (
        "conv", [20, 25, 25], "relu", [5, 5], 520)
    assert (pool["kind"], pool["shape"], pool["pool"], pool["params"]) == ("pool", [20, 12, 12], models.POOL, 0)
    assert (flat["kind"], flat["units"], flat["params"]) == ("flatten", 2880, 0)
    assert (out["units"], out["activation"], out["params"]) == (3, "softmax", 8643)


def test_lstm_layers_carry_steps():
    shapes, _ = shapes_of("lstm", 29)
    inp, lstm, out = layer_specs("lstm", shapes, 29, seq_len=5)
    assert inp["shape"] == [5, 29] and inp["steps"] == 5
    assert (lstm["units"], lstm["steps"], lstm["params"]) == (75, 5, 31800)
    assert out["activation"] == "softmax" and out["params"] == 228


def test_autoencoder_encoders_report_decoder_params():
    shapes, _ = shapes_of("autoencoder", 29, 20, 10)
    inp, e1, e2, out = layer_specs("autoencoder", shapes, 29)
    # params dell'encoder = encoder + decoder; decoderParams = la parte di decoder
    assert (e1["units"], e1["params"], e1["decoderParams"]) == (20, 20 * 29 + 20 + 29 * 20 + 29, 29 * 20 + 29)
    assert (e2["units"], e2["params"], e2["decoderParams"]) == (10, 10 * 20 + 10 + 20 * 10 + 20, 20 * 10 + 20)
    assert (out["label"], out["params"]) == ("Softmax", 33)


def test_unassigned_keys_or_unexpected_shapes_raise():
    shapes, _ = shapes_of("multilayer", 29)
    with pytest.raises(ValueError, match="non assegnate"):
        layer_specs("multilayer", {**shapes, "extra.weight": (3, 3)}, 29)
    with pytest.raises(ValueError):
        layer_specs("multilayer", {"hidden.weight": (25, 29)}, 29)
    with pytest.raises(ValueError):
        layer_specs("resnet", shapes, 29)
