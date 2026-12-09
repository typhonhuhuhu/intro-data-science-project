"""Verify the real local HTTP request against the saved B development prediction."""
import json
from threading import Thread
from urllib.request import Request, urlopen

import numpy as np

from severity_local_service import create_server
from severity_research_b import RESULTS, ROOT, SeverityResearchB
from severity_stage234 import FACILITIES


def main():
    payload = json.loads((ROOT / "Analysis/severity_runtime/request_example.json").read_text())
    record = payload["records"][0]
    for name in FACILITIES:
        record.pop(name)
    row_id = 746592
    with np.load(ROOT / "Analysis/severity_separated_evaluation/2021_evaluation.npz") as saved:
        expected = saved["B_raw"][saved["base_row"] == row_id]
        assert expected.shape == (1, 4)

    runtime = SeverityResearchB()
    with create_server(port=0, runtime=runtime) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(url + "/health", timeout=10) as response:
                health = json.load(response)
            request = Request(url + "/predict", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                result = json.load(response)
        finally:
            server.shutdown()
            worker.join(timeout=10)
    prediction = result["predictions"][0]
    assert health["model_version"] == result["model_version"] == runtime.model_version
    assert prediction["most_likely_grade"] == str(int(expected[0].argmax()) + 1)
    actual = [prediction["probabilities"][str(i)] for i in range(1, 5)]
    np.testing.assert_allclose(actual, expected[0], rtol=0, atol=1e-12)
    for name, obj in [
        ("request_example.json", payload), ("response_example.json", result),
        ("interface_verification.json", dict(http_parity=True, base_row=row_id,
              max_absolute_probability_difference=float(np.max(np.abs(expected[0] - actual))))),
    ]:
        (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Health and prediction endpoints matched the frozen offline B result.")


if __name__ == "__main__":
    main()
