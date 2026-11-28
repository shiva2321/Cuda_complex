from pathlib import Path
import json

import pytest

from cplx_harness.flags import FLAG_PROFILES, profile_flags, render_flags_markdown
from cplx_harness.runner import run_sampled


def test_flag_profiles_match_cmake_contract() -> None:
    assert profile_flags("default") == ()
    assert "--fmad=false" in profile_flags("nofma")
    assert "--ftz=true" in profile_flags("ftz")
    assert "--use_fast_math" in profile_flags("fastmath")
    with pytest.raises(ValueError):
        profile_flags("nonexistent")


def test_flag_profiles_nvrtc_compile_and_execute(tmp_path: Path) -> None:
    runs: dict[str, Path] = {}
    for prof, flags in FLAG_PROFILES.items():
        res = run_sampled("cplx", "mul", "f32", "unit_box", 256, seed=7, flags=flags, check_specials=True)
        assert res.n == 256
        p = tmp_path / f"{prof}.json"
        p.write_text(json.dumps({"results": [res.to_dict()]}), encoding="utf-8")
        runs[prof] = p
    out_md = tmp_path / "flags.md"
    render_flags_markdown(runs, out_md)
    text = out_md.read_text(encoding="utf-8")
    assert "`nofma`" in text and "`ftz`" in text and "`fastmath`" in text
