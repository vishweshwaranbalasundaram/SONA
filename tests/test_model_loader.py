from sona.model_loader import ModelLoader,ModelValidationError


def test_load_experiment25():
    bundle=ModelLoader("outputs/experiment25_reliability_controller.joblib").load()
    assert set(bundle["models"])=={"BPSK","QPSK","16QAM"}
    assert len(bundle["features"])==9


def test_missing_artifact():
    try:
        ModelLoader("outputs/missing.joblib").load()
    except FileNotFoundError:
        assert True
    else:
        raise AssertionError("missing artifact must fail")
