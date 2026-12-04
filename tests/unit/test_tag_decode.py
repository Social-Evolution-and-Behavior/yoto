"""Tests for the runtime tag-classifier path used by ``yoto detect``."""

from __future__ import annotations

import numpy as np
import pytest

from yoto.tag_decode import (
    LOGIT_QUANT_SCALE,
    crop_px_of,
    pack_logits,
    unpack_logits,
)
from yoto.tag_family import load_family
from yoto.tag_model import build_model, codebook_bits, is_bit_arch

torch = pytest.importorskip("torch")


#: The ceiling the retired int8 sidecar could represent at its scale.
_OLD_REPRESENTABLE = 127.0 / LOGIT_QUANT_SCALE

#: Presence logits measured on video 000000: a readable tag against a crop a
#: person confirmed holds no tag.  Both exceeded the old ceiling, so both were
#: stored as the same byte -- the separation the model found, discarded on the
#: way to disk.
_TAG_LOGIT, _NO_TAG_LOGIT = 36.8, 8.1


def test_pack_round_trip_keeps_a_presence_logit_distinct():
    """The regression this format exists to prevent.

    Under the old scaled byte both of these clipped to +127 and came back
    equal.  Whatever the codec, it must keep them apart by something close to
    the margin the model actually produced.
    """
    a = np.array([[_TAG_LOGIT, _NO_TAG_LOGIT]], np.float32)
    back = unpack_logits(pack_logits(a))
    assert back[0, 0] > back[0, 1]
    assert (back[0, 0] - back[0, 1]) == pytest.approx(
        _TAG_LOGIT - _NO_TAG_LOGIT, abs=0.05
    )
    # And the old format demonstrably could not.
    assert min(_TAG_LOGIT, _NO_TAG_LOGIT) > _OLD_REPRESENTABLE


def test_pack_does_not_clip_anything_the_head_can_emit():
    """No saturation at any magnitude a classifier head reaches."""
    logits = np.array([[-300.0, -40.0, 0.0, 40.0, 300.0]], np.float32)
    back = unpack_logits(pack_logits(logits))
    assert np.isfinite(back).all()
    np.testing.assert_allclose(back, logits, rtol=1e-3)


def test_pack_resolves_a_close_decision_finely():
    """Near zero -- where a threshold actually sits -- resolution must be fine."""
    rng = np.random.default_rng(0)
    logits = rng.uniform(-8.0, 8.0, (500, 37)).astype(np.float32)
    back = unpack_logits(pack_logits(logits))
    assert np.abs(back - logits).max() < 0.5 / LOGIT_QUANT_SCALE


def test_unpack_still_reads_a_legacy_int8_sidecar():
    """Sidecars written before the change must keep loading, at their scale."""
    legacy = np.array([[16, -32, 127]], np.int8)
    back = unpack_logits(legacy, scale=LOGIT_QUANT_SCALE)
    np.testing.assert_allclose(back, [[1.0, -2.0, _OLD_REPRESENTABLE]])


def test_pack_is_two_bytes_per_value():
    """Dense is the whole point: 74 bytes a box, not an object column."""
    packed = pack_logits(np.zeros((100, 37), np.float32))
    assert packed.dtype == np.float16
    assert packed.nbytes == 100 * 37 * 2


def test_crop_px_prefers_the_checkpoint():
    assert crop_px_of({"input_px": 64}) == 64
    assert crop_px_of({"crop_px": 56}) == 56
    assert crop_px_of({}) == 48


def test_decode_bits_picks_the_exact_codeword():
    """Clean logits for a known id must decode back to that id."""
    from yoto.tag_model import decode_bits

    bits = torch.from_numpy(codebook_bits("tag36ARTag", 40))
    for want in (0, 7, 39):
        logits = torch.zeros(1, 37)
        logits[0, :36] = (bits[want] * 2.0 - 1.0) * 8.0
        logits[0, 36] = 8.0
        d = decode_bits(logits, bits)
        assert int(d.tag_id[0]) == want
        assert float(d.tag_prob[0]) > 0.99
        assert float(d.confidence[0]) > 0.5
        # The unsquashed terms must agree with the product they form.
        assert float(d.tag_logit[0]) == pytest.approx(8.0)
        assert float(d.confidence[0]) == pytest.approx(
            float(torch.sigmoid(d.bit_margin[0]) * torch.sigmoid(d.tag_logit[0])),
            rel=1e-5,
        )


def test_confidence_is_margin_times_presence():
    """`clf_confidence` alone cannot separate the two failure modes.

    This is why `detect` stores `clf_tag_prob` as its own column: an
    unreadable tag and a non-tag can produce the same confidence.
    """
    from yoto.tag_model import decode_bits

    bits = torch.from_numpy(codebook_bits("tag36ARTag", 40))
    readable_but_absent = torch.zeros(1, 37)
    readable_but_absent[0, :36] = (bits[3] * 2.0 - 1.0) * 8.0
    readable_but_absent[0, 36] = -8.0  # confident it is NOT a tag

    present_but_unreadable = torch.zeros(1, 37)
    present_but_unreadable[0, 36] = 8.0  # confident it IS a tag, bits at chance

    d1 = decode_bits(readable_but_absent, bits)
    d2 = decode_bits(present_but_unreadable, bits)
    assert float(d1.tag_prob) < 0.01 and float(d2.tag_prob) > 0.99
    # Both end up with a low confidence, for opposite reasons.
    assert float(d1.confidence) < 0.1 and float(d2.confidence) < 0.6
    # Which the stored factors tell apart: readable but absent has the margin,
    # present but unreadable has the presence.
    assert float(d1.bit_margin) > float(d2.bit_margin)
    assert float(d1.tag_logit) < float(d2.tag_logit)


def test_restrict_codebook_maps_back_to_real_ids():
    from yoto.tag_decode import restrict_codebook

    bits = torch.from_numpy(codebook_bits("tag36ARTag", 240))
    narrow, id_map = restrict_codebook(bits, [5, 11, 200, 11])
    assert narrow.shape == (3, 36)
    assert id_map.tolist() == [5, 11, 200]
    torch.testing.assert_close(narrow[1], bits[11])


def test_is_bit_arch_covers_the_shipped_archs():
    assert is_bit_arch("stn-bitcnn") and is_bit_arch("bitcnn-hires")
    assert not is_bit_arch("smallcnn") and not is_bit_arch("stn-cnn")


def test_dropped_backbones_fail_loudly():
    """resnet/timm were removed; asking for them must not silently fall back."""
    with pytest.raises(ValueError, match="unknown arch"):
        build_model("resnet18", 241)
    with pytest.raises(ValueError, match="unknown arch"):
        build_model("timm:convnext_tiny", 241)


def test_family_codebook_loads_from_the_core_package():
    """tag_family moved out of tuning; its data dir must still resolve."""
    fam = load_family("tag36ARTag")
    assert fam.nbits == 36 and fam.ncodes > 240
    assert codebook_bits("tag36ARTag", 40).shape == (40, 36)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fast_inference_keeps_the_stn_in_fp32():
    """bf16 autocast must not reach the localiser or the resample.

    A sampling coordinate in bf16 is good to ~0.4%, about 0.1 px on a 48 px
    crop against tag cells ~1.6 px wide, so the STN guards itself with
    ``autocast(enabled=False)``.  If that guard is ever removed, the warp
    silently loses geometric precision -- assert the dtype instead.
    """
    from yoto.tag_model import build_model

    model = build_model("stn-bitcnn", 241).cuda().eval()
    seen = {}

    def hook(_module, _inp, out):
        seen["grid_dtype"] = out.dtype

    model.loc.register_forward_hook(hook)
    x = torch.zeros(2, 1, 48, 48, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(x.contiguous(memory_format=torch.channels_last))
    assert seen["grid_dtype"] == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_classify_crops_runs_on_device_resident_uint8():
    """The detect hook hands over a uint8 GPU tensor; shapes must come back."""
    from yoto.tag_decode import classify_crops
    from yoto.tag_model import build_model

    model = build_model("stn-bitcnn", 241).cuda().eval()
    bits = torch.from_numpy(codebook_bits("tag36ARTag", 240)).cuda()
    crops = torch.randint(0, 255, (7, 48, 48), dtype=torch.uint8, device="cuda")
    pr = classify_crops(model, crops, bits)
    assert pr.tag_id.shape == (7,) and pr.confidence.shape == (7,)
    assert pr.tag_prob.shape == (7,)
    assert pr.bit_margin.shape == (7,) and pr.tag_logit.shape == (7,)
    assert pr.logits.shape == (7, 37) and pr.logits.dtype == np.float32
    assert pr.tag_id.min() >= 0 and pr.tag_id.max() < 240
    # The presence logit must be the raw column, not its sigmoid.
    np.testing.assert_allclose(pr.tag_logit, pr.logits[:, -1], rtol=1e-5)


def test_classify_crops_handles_a_frame_with_no_boxes():
    """A frame YOLO found nothing in must not break the batch split."""
    from yoto.tag_decode import classify_crops

    pr = classify_crops(None, torch.zeros(0, 48, 48), None)
    assert len(pr.tag_id) == 0 and len(pr.confidence) == 0
    assert len(pr.tag_prob) == 0 and len(pr.bit_margin) == 0
    assert len(pr.tag_logit) == 0
    assert pr.logits.shape[0] == 0


def test_a_centre_crop_checkpoint_is_refused(tmp_path):
    """The centre crop is gone: a checkpoint trained on it must not load."""
    from yoto.exceptions import ModelLoadError
    from yoto.tag_decode import load_classifier
    from yoto.tag_model import build_model

    for mode in (None, "center"):
        ck = {
            "state_dict": build_model("smallcnn", 241).state_dict(),
            "arch": "smallcnn",
            "n_classes": 241,
        }
        if mode:
            ck["crop_mode"] = mode
        p = tmp_path / f"m_{mode}.pt"
        torch.save(ck, p)
        with pytest.raises(ModelLoadError, match="train-classifier") as err:
            load_classifier(p, device=torch.device("cpu"))
        assert "tag classifier" in str(err.value)
        assert "YOLO" not in str(err.value)


def test_a_box_checkpoint_loads(tmp_path):
    from yoto.tag_decode import load_classifier
    from yoto.tag_model import build_model

    p = tmp_path / "m.pt"
    torch.save(
        {
            "state_dict": build_model("smallcnn", 241).state_dict(),
            "arch": "smallcnn",
            "n_classes": 241,
            "crop_mode": "box",
        },
        p,
    )
    _m, ck, bits = load_classifier(p, device=torch.device("cpu"))
    assert ck["crop_mode"] == "box" and bits is None


def test_crop_pad_defaults_for_box_checkpoints():
    from yoto.tag_decode import crop_pad_of

    # The pad is the one the donors were harvested with, not the caller's.
    assert crop_pad_of({}) == 0.34
    assert crop_pad_of({"crop_pad_ratio": 0.5}) == 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gather_boxes_scales_the_box_to_the_output():
    """A box drawn exactly on a square must fill the output; 2x must quarter it."""
    import numpy as np

    from yoto.tag_decode import gather_boxes

    img = np.zeros((400, 400), np.uint8)
    img[178:222, 178:222] = 255  # 44x44 centred at (200, 200)
    plane = torch.from_numpy(img).cuda()
    t = lambda v: torch.tensor([float(v)], device="cuda")  # noqa: E731

    full = gather_boxes(plane, t(200), t(200), t(44), t(44), 48).cpu().numpy()[0]
    half = gather_boxes(plane, t(200), t(200), t(88), t(88), 48).cpu().numpy()[0]
    assert (full > 128).mean() > 0.90
    assert 0.20 < (half > 128).mean() < 0.30


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gather_boxes_centres_a_box_against_the_frame_edge():
    """Window clamping near an edge must not shift the box off centre."""
    import numpy as np

    from yoto.tag_decode import gather_boxes

    img = np.zeros((400, 400), np.uint8)
    img[310:330, 30:50] = 255  # 20x20 centred at (40, 320), hard against x=0
    plane = torch.from_numpy(img).cuda()
    t = lambda v: torch.tensor([float(v)], device="cuda")  # noqa: E731

    out = gather_boxes(plane, t(40), t(320), t(44), t(44), 48).cpu().numpy()[0]
    ys, xs = np.nonzero(out > 128)
    # Centred to within a pixel of the output centre (23.5).
    assert abs(xs.mean() - 23.5) < 1.5 and abs(ys.mean() - 23.5) < 1.5


def test_tta_of_defaults_false_and_reads_checkpoint() -> None:
    """TTA travels in the checkpoint: the shipped threshold is calibrated
    under it, so a missing field must not silently claim it was on."""
    from yoto.tag_decode import tta_of

    assert tta_of({}) is False
    assert tta_of({"tta": True}) is True
    assert tta_of({"tta": False}) is False
