from dataclasses import replace
import json

import numpy as np
import pytest

from speech_enhancement.core.contracts import AudioBuffer, EnhancementResult
from speech_enhancement.evaluation.metrics import snr_db, snr_improvement
from speech_enhancement.evaluation.schemas import BenchmarkCase
from speech_enhancement.evaluation.runner import run_benchmark
from speech_enhancement.processing import timing


def audio(values, rate=16000):
    return AudioBuffer(np.array(values, dtype=np.float32), rate)


def toy_case(case_id="toy"):
    return BenchmarkCase(case_id, audio([1.5, -.5, .5, -1.5]), audio([1, -1, 1, -1]))


class IdentityDenoiser:
    def enhance(self, audio, *, noise_reference=None):
        return EnhancementResult(AudioBuffer(audio.samples.copy(), audio.sample_rate), "identity")


def run(cases=None, methods=None, **kwargs):
    methods = {"identity": IdentityDenoiser()} if methods is None else methods
    configs = {key: {"test_only": True} for key in methods}
    return run_benchmark([toy_case()] if cases is None else cases, methods,
                         method_configs=configs, **kwargs)


def test_hand_calculation_and_doubled_noise():
    case = toy_case()
    assert snr_db(case.clean, case.noisy).value == pytest.approx(6.020599913279624)
    doubled = audio([2, 0, 0, -2])
    assert snr_db(case.clean, doubled).value == pytest.approx(0, abs=1e-12)


def test_identity_improvement_and_immutable_original():
    case = toy_case()
    before = case.noisy.samples.copy()
    row = run([case])[0]
    assert row.status == "ok"
    assert row.snr_improvement_db.value == pytest.approx(0, abs=1e-12)
    np.testing.assert_array_equal(case.noisy.samples, before)


def test_silence_perfect_zero_reference_and_json():
    case = toy_case()
    silent = audio([0] * 4)
    assert snr_db(case.clean, silent).value == pytest.approx(0, abs=1e-12)
    perfect = snr_db(case.clean, case.clean)
    assert (perfect.value, perfect.status) == (None, "positive_infinity")
    assert snr_db(silent, silent).status == "undefined_reference"
    assert snr_db(silent, case.noisy).status == "undefined_reference"
    assert snr_improvement(perfect, perfect).status == "nonfinite_operand"
    json.dumps(perfect.__dict__, allow_nan=False)


def test_silent_output_can_improve_negative_input_snr():
    clean = audio([1, -1, 1, -1])
    noisy = audio([3, 1, -1, -3])  # noise energy 16, clean energy 4
    original = snr_db(clean, noisy)
    silent = snr_db(clean, audio([0] * 4))
    assert original.value == pytest.approx(-6.020599913279624)
    assert snr_improvement(original, silent).value == pytest.approx(6.020599913279624)


@pytest.mark.parametrize("bad", [audio([1, 2]), audio([1, 2, 3, 4], 8000)])
def test_metric_mismatch(bad):
    with pytest.raises(ValueError):
        snr_db(toy_case().clean, bad)


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf]])
def test_invalid_buffer_rejected(values):
    with pytest.raises(ValueError):
        audio(values)


def test_revalidate_mutated_buffer():
    case = toy_case()
    case.noisy.samples[0] = np.nan
    assert run([case])[0].status == "invalid_input"


def test_float64_before_subtraction_and_gain_sensitivity():
    maximum = np.finfo(np.float32).max
    assert snr_db(audio([maximum]), audio([-maximum])).value == pytest.approx(-6.020599913279624)
    case = toy_case()
    assert snr_db(case.clean, audio(case.noisy.samples * .5)).value != pytest.approx(
        snr_db(case.clean, case.noisy).value
    )


def test_fake_clock_and_forwarded_profile(monkeypatch):
    clock = iter([10.0, 10.125])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(clock))
    case = toy_case()
    profile = audio([.1, -.1])
    class Spy:
        def enhance(self, received, *, noise_reference=None):
            assert received is case.noisy
            assert noise_reference is profile
            return IdentityDenoiser().enhance(received)
    result, seconds = timing.measure_enhancement(Spy(), case.noisy, noise_reference=profile)
    assert result.method_id == "identity"
    assert seconds == .125


@pytest.mark.parametrize("fault", ["length", "rate", "id", "type", "nan", "mutation", "exception"])
def test_failure_rows_continue_and_do_not_contaminate_next_method(fault):
    class Broken:
        def enhance(self, received, *, noise_reference=None):
            if fault == "exception":
                raise RuntimeError("intentional test failure")
            if fault == "type":
                return received
            if fault == "mutation":
                received.samples[:] = 0
            output = received.samples.copy()
            if fault == "length":
                output = output[:-1]
            result = EnhancementResult(AudioBuffer(output, 8000 if fault == "rate" else 16000),
                                       "wrong" if fault == "id" else "broken")
            if fault == "nan":
                result.audio.samples[0] = np.nan
            return result
    rows = run(methods={"broken": Broken(), "identity": IdentityDenoiser()})
    assert len(rows) == 2
    assert rows[0].status == ("error" if fault == "exception" else "invalid_output")
    assert rows[0].output_snr_db.value is None
    assert rows[0].elapsed_seconds is None if fault == "exception" else rows[0].elapsed_seconds >= 0
    assert rows[1].status == "ok"
    assert rows[1].snr_improvement_db.value == pytest.approx(0)


def test_runner_spy_sees_only_private_noisy_and_optional_profile():
    case = replace(toy_case(), noise_reference=audio([.1, -.1]))
    class Spy:
        def enhance(self, received, *, noise_reference=None):
            assert received is not case.noisy
            assert not np.shares_memory(received.samples, case.clean.samples)
            np.testing.assert_array_equal(received.samples, case.noisy.samples)
            np.testing.assert_array_equal(noise_reference.samples, case.noise_reference.samples)
            return IdentityDenoiser().enhance(received)
    assert run([case], {"identity": Spy()})[0].status == "ok"


def test_warmup_repeats_capture_exact_call_and_snapshot():
    outputs = []
    class Counted:
        count = 0
        def enhance(self, received, *, noise_reference=None):
            self.count += 1
            result = IdentityDenoiser().enhance(received)
            outputs.append(result)
            return result
    method = Counted()
    captured = []
    config = {"nested": {"value": 1}}
    rows = run_benchmark([toy_case()], {"identity": method},
                         method_configs={"identity": config}, warmup_runs=1, measured_runs=2,
                         on_result=lambda c, m, i, result: captured.append(result))
    assert method.count == 3 and len(rows) == 2
    assert captured[0] is outputs[1] and captured[1] is outputs[2]
    config["nested"]["value"] = 99
    assert rows[0].method_config["nested"]["value"] == 1


def test_warmup_failure_has_explicit_rows():
    class Failing:
        count = 0
        def enhance(self, audio, *, noise_reference=None):
            self.count += 1
            raise RuntimeError("warmup failed")
    method = Failing()
    rows = run(methods={"broken": method}, warmup_runs=1, measured_runs=2)
    assert method.count == 1 and len(rows) == 2
    assert all(row.status == "error" and "warmup" in row.error for row in rows)


@pytest.mark.parametrize("kwargs", [{"warmup_runs": -1}, {"measured_runs": 0}, {"measured_runs": True}])
def test_invalid_run_counts(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        run([toy_case(), toy_case()])


def test_profile_mutation_is_detected():
    case = replace(toy_case(), noise_reference=audio([.1, -.1]))
    class Mutator:
        def enhance(self, received, *, noise_reference=None):
            noise_reference.samples[:] = 0
            return IdentityDenoiser().enhance(received)
    assert run([case], {"identity": Mutator()})[0].status == "invalid_output"
    assert case.noise_reference.samples[0] == pytest.approx(.1)


def test_setup_errors_and_callback_failure_are_not_hidden():
    with pytest.raises(ValueError):
        run([])
    with pytest.raises(ValueError):
        run_benchmark([toy_case()], {"identity": IdentityDenoiser()}, method_configs={})
    with pytest.raises(ValueError):
        run_benchmark([toy_case()], {"identity": IdentityDenoiser()},
                      method_configs={"identity": {"bad": float("nan")}})
    def failing_callback(*args):
        raise OSError("Intentional artifact error")
    with pytest.raises(OSError, match="artifact error"):
        run(on_result=failing_callback)


def test_invalid_input_retains_valid_metadata():
    case = replace(toy_case(), metadata={"noise_type": "synthetic", "seed": 7})
    case.noisy.samples[0] = np.inf
    row = run([case])[0]
    assert row.status == "invalid_input" and row.elapsed_seconds is None
    assert row.case_metadata == {"noise_type": "synthetic", "seed": 7}


@pytest.mark.parametrize("value,status", [(None, "finite"), (True, "finite"),
    (np.nan, "finite"), (np.inf, "finite"), (0., "positive_infinity"), (None, "typo")])
def test_metric_value_invariants(value, status):
    from speech_enhancement.evaluation.metrics import MetricValue
    with pytest.raises((TypeError, ValueError)):
        MetricValue(value, status)


def test_waveform_hash_and_semantic_alignment_sensitivity():
    from speech_enhancement.evaluation.runner import waveform_sha256
    case = toy_case()
    assert waveform_sha256(case.noisy) == waveform_sha256(audio(case.noisy.samples))
    assert waveform_sha256(case.noisy) != waveform_sha256(audio(case.noisy.samples, 8000))
    # Cùng length/rate nhưng lệch samples vẫn phải ảnh hưởng metric; không tự align.
    assert snr_db(case.clean, audio(np.roll(case.clean.samples, 1))).value < 0


def test_shared_service_timer_excludes_copy_and_keeps_old_api(monkeypatch):
    from speech_enhancement.processing import service
    events = []
    original_copy = service._private_copy
    def copy(audio):
        events.append("copy")
        return original_copy(audio)
    clock = iter([2., 2.25])
    def counter():
        events.append("clock")
        return next(clock)
    class Checked:
        def enhance(self, received, *, noise_reference=None):
            events.append("enhance")
            assert not received.samples.flags.writeable
            return IdentityDenoiser().enhance(received)
    monkeypatch.setattr(service, "_private_copy", copy)
    monkeypatch.setattr(timing, "perf_counter", counter)
    result, elapsed = service.enhance_audio_with_timing(Checked(), toy_case().noisy,
                                                       expected_method_id="identity")
    assert events == ["copy", "clock", "enhance", "clock"]
    assert elapsed == .25 and "elapsed_seconds" not in result.diagnostics
    assert isinstance(service.enhance_audio(IdentityDenoiser(), toy_case().noisy,
                                          expected_method_id="identity"), EnhancementResult)


@pytest.mark.parametrize("clock_values", [[5., 4.], [5., float("inf")]])
def test_invalid_clock_never_serializes_bad_time(monkeypatch, clock_values):
    values = iter(clock_values)
    monkeypatch.setattr(timing, "perf_counter", lambda: next(values))
    row = run()[0]
    assert row.status == "error" and row.elapsed_seconds is None


def test_runner_rejects_generator_instead_of_silently_consuming_it():
    with pytest.raises(TypeError):
        run((case for case in [toy_case()]))
