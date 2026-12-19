import pytest
import numpy as np
import src.dsp.audio as dsp
import src.dsp.vocoder_bench as bench


@pytest.fixture(scope="module")
def vocos():
    vocos = dsp.load_vocos()
    return vocos


@pytest.fixture
def waveform():
    t = np.linspace(0, 1, 24000, endpoint = False)
    waveform = 0.5*np.sin(2*np.pi*440*t).astype(np.float32)
    return waveform


@pytest.fixture
def log_mel(waveform):
    log_mel = dsp.extract_log_mel(waveform)
    return log_mel


@pytest.mark.vocos
def test_load_vocos(vocos):
    assert not vocos.training, "Eval is not active"


@pytest.mark.vocos
def test_reconstruct_vocos(vocos, log_mel, waveform):
    audio = dsp.reconstruct_vocos(log_mel, vocos)

    assert audio.ndim == 1, "Invalid audio"
    assert audio.dtype == np.float32, "Invalid Datatype of audio"
    assert audio.size > 0 and np.isfinite(audio).all(), "Corrupt Reconstructed Audio"
    assert np.max(np.abs(audio)) > 0, "Dead silent audio"
    assert np.abs(len(waveform)-len(audio)) <= dsp.AudioConfig().n_fft, "Sample length isn't close to waveform length" 


def test_reconstruct_griffinlim(log_mel, waveform):
    audio = dsp.reconstruct_griffinlim(log_mel)

    assert audio.ndim == 1, "Invalid audio"
    assert audio.dtype == np.float32, "Invalid Datatype of audio"
    assert audio.size > 0 and np.isfinite(audio).all(), "Corrupt Reconstructed Audio"
    assert np.max(np.abs(audio)) > 0, "Dead silent audio"
    assert np.abs(len(waveform)-len(audio)) <= dsp.AudioConfig().n_fft, "Sample length isn't close to waveform length" 


def test_load_save_audio(tmp_path, waveform):
    
    assert waveform.ndim == 1, "Waveform dimension is not 1"
    assert waveform.size > 0 and np.isfinite(waveform).all(), "Waveform is corrupt"
    
    path = tmp_path / "test.wav"
    save_path = dsp.save_audio(path, waveform)
    assert save_path.exists() and save_path.stat().st_size > 0, "File not saved"

    
    audio = dsp.load_audio(save_path)
    assert audio.dtype == np.float32, "Invalid data type of waveform"
    assert audio.shape == waveform.shape, "Invalid shape of audio array"
    assert np.allclose(waveform, audio, atol=1e-3), "Audio not loaded properly"

    with pytest.raises(FileNotFoundError):
        dsp.load_audio(tmp_path / "audio.wav")


    with pytest.raises(ValueError):
        log_mel_invalid = np.array(np.full((100,10), np.nan), dtype=np.float32)
        dsp.reconstruct_griffinlim(log_mel_invalid)
    with pytest.raises(ValueError):
        dsp.compute_stft_magnitude(np.array([[2,3,4], [6,7,8]]))
    with pytest.raises(ValueError):
        dsp.reconstruct_vocos(np.array([]), model=None)
    with pytest.raises(ValueError):
        dsp.save_audio(tmp_path/"wav.wav", np.array([np.inf]))


def test_compute_stft_magnitude(waveform):
    
    stft_magnitude = dsp.compute_stft_magnitude(waveform)

    sr = dsp.AudioConfig.sr
    n_fft = dsp.AudioConfig.n_fft
    hop = dsp.AudioConfig.hop_length
    loudest_bin = (sr/n_fft) * np.argmax(np.mean(stft_magnitude, axis=-1))

    assert stft_magnitude.shape == (dsp.AudioConfig.n_fft//2 +1, 1 + 24000//hop), "Invalid shape of stft magnitude"
    assert stft_magnitude.dtype == np.float32, "Invalid datatype of stft magnitude"
    assert abs(loudest_bin - 440) <= sr/n_fft, "loudest bin not near 440"


def test_extract_log_mel(log_mel):
    a = np.zeros(24000, dtype=np.float32)
    b = dsp.extract_log_mel(a)
    
    assert np.isfinite(b).all(), "b is not finite"
    assert log_mel.shape[1] == 1 + 24000 // dsp.AudioConfig().hop_length, "Invalid log_mel_shape"
    assert log_mel.max() > b.max(), "waveform of 440Hz has less energy than silence "
    assert np.allclose(b, np.log(dsp.AudioConfig().mel_clip_min)), "Silence doesn't clamp cleanly"
    assert np.isfinite(log_mel).all() and log_mel.ndim==2,"Invalid log_mel"
    assert log_mel.shape[0] == dsp.AudioConfig().n_mels, "Invalid dimension of log_mel"


def test_compute_log_mel_error():
    zeros = np.zeros((100, 10), dtype=np.float32)
    twos = np.full((100, 10), 2.0, dtype=np.float32)

    identical = bench.compute_log_mel_error(zeros, zeros)
    assert identical.mae == pytest.approx(0.0)
    assert identical.rmse == pytest.approx(0.0)

    offset = bench.compute_log_mel_error(zeros, twos)
    assert offset.mae == pytest.approx(2.0)
    assert offset.rmse == pytest.approx(2.0)

    # Extra trailing frames on the longer spectrogram should be trimmed cleanly
    longer = np.zeros((100, 12), dtype=np.float32)
    longer[:, 8:] = 99.0
    shorter = np.zeros((100, 8), dtype=np.float32)
    trimmed = bench.compute_log_mel_error(longer, shorter)
    assert trimmed.mae == pytest.approx(0.0)
    assert trimmed.rmse == pytest.approx(0.0)

    bad_3d = np.zeros((1, 100, 10), dtype=np.float32)
    bad_1d = np.zeros((100,), dtype=np.float32)
    bad_mels = np.zeros((80, 10), dtype=np.float32)
    empty_frames = np.zeros((100, 0), dtype=np.float32)
    with_nan = np.full((100, 10), np.nan, dtype=np.float32)

    for bad_a, bad_b in [
        (bad_3d, zeros),
        (zeros, bad_3d),
        (bad_1d, bad_1d),
        (zeros, bad_mels),
        (zeros, empty_frames),
        (with_nan, zeros),
    ]:
        with pytest.raises(ValueError):
            bench.compute_log_mel_error(bad_a, bad_b)


def test_plot_spectrogram_comparison(tmp_path):
    rng = np.random.default_rng(0)
    orig = rng.uniform(-10.0, 0.0, size=(100, 20)).astype(np.float32)
    gl = rng.uniform(-10.0, 0.0, size=(100, 18)).astype(np.float32)
    vocos_mel = rng.uniform(-10.0, 0.0, size=(100, 19)).astype(np.float32)

    out_path = bench.plot_spectrogram_comparison(
        orig, gl, vocos_mel, tmp_path / "nested" / "comparison.png"
    )
    assert out_path.is_file()
    raw = out_path.read_bytes()
    assert len(raw) > 0
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")

    for bad_mel in [
        np.zeros((100,), dtype=np.float32),
        np.zeros((80, 20), dtype=np.float32),
        np.zeros((100, 0), dtype=np.float32),
        np.full((100, 20), np.nan, dtype=np.float32),
    ]:
        with pytest.raises(ValueError):
            bench.plot_spectrogram_comparison(bad_mel, gl, vocos_mel, tmp_path / "bad.png")


@pytest.mark.vocos
def test_run_vocoder_benchmark(tmp_path, waveform):
    input_wav = dsp.save_audio(tmp_path / "input.wav", waveform)
    out_dir = tmp_path / "out"
    plot_path = tmp_path / "plots" / "bench.png"

    result = bench.run_vocoder_benchmark(
        audio_path=input_wav,
        duration=1.0,
        out_dir=out_dir,
        plot_path=plot_path,
    )

    assert result.original_path.is_file()
    assert result.gl_path.is_file()
    assert result.vocos_path.is_file()
    assert result.plot_path.is_file()
    assert result.vocos_mae >= 0.0 and np.isfinite(result.vocos_mae)
    assert result.gl_mae >= 0.0 and np.isfinite(result.gl_mae)
    assert result.vocos_rmse >= 0.0 and np.isfinite(result.vocos_rmse)
    assert result.gl_rmse >= 0.0 and np.isfinite(result.gl_rmse)
    assert result.vocos_time > 0.0
    assert result.gl_time > 0.0