"""Edge model: ONNX FP32 gives the same predictions as scikit-learn; INT8 stays close."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")


@pytest.fixture(scope="module")
def edge_models(processed, tmp_path_factory):
    import yaml

    from src import edge

    p = yaml.safe_load((edge.ROOT / "params.yaml").read_text())["edge"]
    X, y = edge.load("train")
    model = edge.build({**p, "max_iter": 200}).fit(X, y)
    d = tmp_path_factory.mktemp("edge")
    edge.export_onnx(model, d / "fp32.onnx")
    edge.quantise(d / "fp32.onnx", d / "int8.onnx")
    return model, d


def test_onnx_fp32_matches_sklearn_on_the_test_set(edge_models):
    from src import edge

    model, d = edge_models
    Xt, _ = edge.load("test")
    p_sk = model.predict_proba(Xt)[:, 1]
    p_onnx = edge.onnx_proba(edge.session(d / "fp32.onnx"), Xt)
    assert np.max(np.abs(p_sk - p_onnx)) < 1e-4
    assert np.array_equal(p_sk >= 0.5, p_onnx >= 0.5)


def test_int8_is_smaller_and_close(edge_models):
    from src import edge

    model, d = edge_models
    assert (d / "int8.onnx").stat().st_size < (d / "fp32.onnx").stat().st_size
    Xt, _ = edge.load("test")
    p_int8 = edge.onnx_proba(edge.session(d / "int8.onnx"), Xt)
    assert np.mean((p_int8 >= 0.5) == (model.predict_proba(Xt)[:, 1] >= 0.5)) > 0.98
