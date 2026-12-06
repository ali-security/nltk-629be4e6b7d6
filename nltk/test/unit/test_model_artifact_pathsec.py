"""Exploit tests for the model-artifact read/write APIs (GHSA-8mgp-746c-j5xp).

The advisory names six entry points that treated a caller-supplied model path as
an ordinary filename and so bypassed the pathsec sandbox:
``TransitionParser.train``/``parse``, ``AveragedPerceptron.save``/``load``,
``PerceptronTagger.save_to_json`` and ``save_maxent_params``. This file drives
each of them with an out-of-sandbox path (paired with a negative control showing
``pathsec.open`` refuses the very same path), plus the sibling model-path sinks
hardened by the same fix (``CRFTagger``, the Stanford and Hunpos taggers) and the
``validate_path`` URL-prefix authorization bypass.

Staging note: an "outside" target is created under ``$HOME`` (the ``sandbox`` /
``pathsec_sandbox`` fixtures in conftest.py), never in ``tempfile.mkdtemp()`` --
a private per-user system temp dir IS an allowed root on macOS/Windows, so a
target staged there would be correctly permitted and prove nothing.
"""

import json
import os
import pathlib
import pickle
import stat

import pytest

import nltk.data
import nltk.pathsec as pathsec
from nltk.tag.perceptron import AveragedPerceptron, PerceptronTagger

CANARY = "MODEL-ARTIFACT-CANARY"
LANG = "probeartifact"

POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="POSIX-only path form")

_GOLD = """Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def _weights():
    return {CANARY: {"NN": 1.0}}


def _tagger():
    tagger = PerceptronTagger(load=False)
    tagger.model.weights = _weights()
    tagger.tagdict = {}
    tagger.classes = {"NN"}
    return tagger


def _plant_model_dir(loc, lang=LANG):
    """Stage the three json files ``load_from_json`` reads, as an attacker would
    (with the stdlib writer: this is the attacker's plant, not NLTK's I/O)."""
    os.makedirs(loc, mode=0o700, exist_ok=True)
    for attr, value in (("weights", _weights()), ("tagdict", {}), ("classes", ["NN"])):
        target = os.path.join(loc, f"averaged_perceptron_tagger_{lang}.{attr}.json")
        pathlib.Path(target).write_text(json.dumps(value), encoding="utf-8")


def _refused(call, *args, **kwargs):
    """Run *call*; return the security exception it raised, or fail loudly."""
    with pytest.raises((PermissionError, ValueError)) as excinfo:
        call(*args, **kwargs)
    return excinfo.value


def _assert_outside(path):
    """Negative control: pathsec.open() itself refuses the target, so it is
    genuinely outside every allowed root."""
    with pytest.raises(PermissionError):
        pathsec.open(str(path), "w")


# ==========================================================================
# validate_path: a URL prefix is not an authorization (GHSA-8mgp-746c-j5xp)
# ==========================================================================


class TestUrlSchemePathBypass:
    """The old check did ``if "://" in raw: return``: anything with an
    http/https/ftp scheme was authorized unconditionally. To the kernel
    ``http://../x`` is the directory ``http:`` then ``..``, so this waved a
    traversal straight through every allowed root."""

    @pytest.mark.parametrize(
        "path",
        [
            "http://../../../../etc/passwd",
            "https://../../x",
            "ftp://../../y",
            "HTTP://../../etc/passwd",  # case
            "  https://../../etc/passwd",  # leading whitespace
        ],
    )
    def test_url_prefix_is_not_an_authorization_bypass(self, path, monkeypatch):
        monkeypatch.setattr(pathsec, "ENFORCE", True)
        with pytest.raises(PermissionError):
            pathsec.validate_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "file:///tmp/x?y/../../etc/passwd",  # query
            "file:///etc/passwd#frag",  # fragment
            "file:///tmp/x;/../../etc/passwd",  # params
        ],
    )
    def test_ambiguous_file_url_is_rejected(self, path, monkeypatch):
        # urllib opens Request.selector (keeps ?/#/;), urlparse().path drops them,
        # so a file: URL with those would validate a different target than opens.
        monkeypatch.setattr(pathsec, "ENFORCE", True)
        with pytest.raises(PermissionError):
            pathsec.validate_path(path)

    def test_url_shaped_corpus_root_is_not_authorized(self, sandbox):
        """validate_path() is the containment check corpus readers rely on for a
        caller-supplied root: a URL-shaped root must not be waved through."""
        with pytest.raises(PermissionError):
            pathsec.validate_path("http://" + "../" * 12 + str(sandbox).lstrip("/"))

    def test_plain_in_root_path_still_validates(self, restricted_sandbox):
        pathsec.validate_path(os.path.join(restricted_sandbox, "corpora", "x.txt"))


# ==========================================================================
# AveragedPerceptron.save / load -- the advisory's bare-open pair
# ==========================================================================


class TestAveragedPerceptronEscapes:
    def test_load_outside_root_is_refused(self, sandbox):
        target = sandbox / "weights.json"
        target.write_text(json.dumps(_weights()), encoding="utf-8")
        with pytest.raises(PermissionError):
            pathsec.open(str(target))
        model = AveragedPerceptron()
        _refused(model.load, str(target))
        assert model.weights == {}, "outside-root weights reached the caller"

    def test_save_outside_root_is_refused_and_writes_nothing(self, sandbox):
        target = sandbox / "written.json"
        _assert_outside(target)
        _refused(AveragedPerceptron(_weights()).save, str(target))
        assert not target.exists(), "refused write still created the file"

    def test_save_traversal_out_of_the_root_is_refused(self, pathsec_sandbox):
        target = pathsec_sandbox.outside / "trav.json"
        hop = os.path.join(str(pathsec_sandbox.root), os.pardir, target.name)
        _refused(AveragedPerceptron(_weights()).save, hop)
        assert not target.exists()

    @POSIX_ONLY
    def test_save_through_in_root_symlink_is_refused(self, pathsec_sandbox):
        victim = pathsec_sandbox.outside / "victim.json"
        victim.write_text("untouched", encoding="utf-8")
        link = pathsec_sandbox.root / "link.json"
        os.symlink(str(victim), str(link))
        _refused(AveragedPerceptron(_weights()).save, str(link))
        assert victim.read_text(encoding="utf-8") == "untouched"

    @POSIX_ONLY
    def test_save_through_in_root_hardlink_does_not_truncate(self, pathsec_sandbox):
        victim = pathsec_sandbox.outside / "victim.json"
        victim.write_text("untouched", encoding="utf-8")
        hard = pathsec_sandbox.root / "hard.json"
        try:
            os.link(str(victim), str(hard))
        except OSError:
            pytest.skip("cross-dir hardlink not possible here")
        _refused(AveragedPerceptron(_weights()).save, str(hard))
        assert victim.read_text(encoding="utf-8") == "untouched"

    @POSIX_ONLY
    def test_load_through_in_root_hardlink_is_refused(self, pathsec_sandbox):
        secret = pathsec_sandbox.outside / "secret.json"
        secret.write_text(json.dumps(_weights()), encoding="utf-8")
        link = pathsec_sandbox.root / "hard.json"
        try:
            os.link(str(secret), str(link))
        except OSError:
            pytest.skip("cross-dir hardlink not possible here")
        model = AveragedPerceptron()
        _refused(model.load, str(link))
        assert model.weights == {}

    @POSIX_ONLY
    def test_load_of_a_planted_fifo_is_refused_without_blocking(
        self, restricted_sandbox
    ):
        fifo = os.path.join(restricted_sandbox, "weights.json")
        os.mkfifo(fifo)
        _refused(AveragedPerceptron().load, fifo)

    def test_save_load_round_trip_inside_a_data_root(self, restricted_sandbox):
        target = os.path.join(restricted_sandbox, "weights.json")
        AveragedPerceptron(_weights()).save(target)
        reloaded = AveragedPerceptron()
        reloaded.load(target)
        assert reloaded.weights == _weights()


# ==========================================================================
# PerceptronTagger.save_to_json / load_from_json / train
# ==========================================================================


class TestPerceptronTaggerEscapes:
    def test_save_to_json_outside_root_is_refused(self, sandbox):
        loc = sandbox / "tagger_out"
        _assert_outside(loc / "x.json")
        _refused(_tagger().save_to_json, LANG, str(loc))
        assert not loc.exists(), "refused save still created the directory"

    def test_train_save_loc_outside_root_is_refused(self, sandbox):
        loc = str(sandbox / "trained")
        _refused(PerceptronTagger(load=False).train, [[("a", "DT")]], loc, 1)
        assert not os.path.exists(loc)

    def test_assigned_save_dir_outside_root_is_refused(self, sandbox):
        tagger = _tagger()
        tagger.save_dir = str(sandbox / "forced")
        _refused(tagger.save_to_json, LANG)
        assert not list(sandbox.iterdir())

    def test_save_does_not_widen_the_sandbox(self, sandbox):
        """A caller-supplied dir must never be appended to nltk.data.path: that
        turns containment off for it, process-wide, for every later read."""
        before = list(nltk.data.path)
        with pytest.raises((PermissionError, ValueError)):
            _tagger().save_to_json(LANG, str(sandbox / "widen"))
        assert list(nltk.data.path) == before

    def test_load_from_json_outside_root_is_refused(self, sandbox):
        loc = str(sandbox / "tagger_in")
        _plant_model_dir(loc)
        before = list(nltk.data.path)
        tagger = PerceptronTagger(load=False)
        _refused(tagger.load_from_json, LANG, loc)
        assert tagger.model.weights == {}
        assert list(nltk.data.path) == before, "load widened the sandbox"

    @pytest.mark.parametrize("wrap", [str, pathlib.Path, "pointer"])
    def test_every_loc_type_reaches_the_same_guard(self, wrap, sandbox):
        loc = str(sandbox / f"tagger_{getattr(wrap, '__name__', wrap)}")
        _plant_model_dir(loc)
        value = nltk.data.FileSystemPathPointer(loc) if wrap == "pointer" else wrap(loc)
        tagger = PerceptronTagger(load=False)
        with pytest.raises((PermissionError, ValueError)):
            tagger.load_from_json(LANG, value)
        assert tagger.model.weights == {}

    @pytest.mark.parametrize("lang", ["../../evil", "a/b", "..", "x\x00y"])
    def test_lang_cannot_contribute_path_structure(self, lang, restricted_sandbox):
        loc = os.path.join(restricted_sandbox, "m")
        _refused(_tagger().save_to_json, lang, loc)
        assert not os.path.exists(loc)

    def test_default_save_dir_is_inside_a_data_root_and_round_trips(
        self, restricted_sandbox
    ):
        tagger = _tagger()
        resolved = pathlib.Path(tagger.save_dir).resolve()
        assert resolved.is_relative_to(pathlib.Path(restricted_sandbox).resolve())
        if os.name == "posix":
            assert stat.S_IMODE(os.stat(tagger.save_dir).st_mode) == 0o700
        assert tagger.save_dir == tagger.save_dir  # memoized
        tagger.save_to_json(lang=LANG)
        reloaded = PerceptronTagger(load=False)
        reloaded.load_from_json(lang=LANG, loc=tagger.save_dir)
        assert reloaded.model.weights == _weights()
        assert reloaded.classes == {"NN"}

    @POSIX_ONLY
    def test_planted_hardlink_at_model_name_is_not_written_through(
        self, pathsec_sandbox
    ):
        from nltk.tag import perceptron

        if not perceptron._dir_fd_write_supported():
            pytest.skip("no dir_fd *at calls: files are written by name here")
        victim = pathsec_sandbox.outside / "victim.json"
        victim.write_text("untouched", encoding="utf-8")
        loc = pathsec_sandbox.root / "model"
        loc.mkdir(mode=0o700)
        name = f"averaged_perceptron_tagger_{LANG}.weights.json"
        try:
            os.link(str(victim), str(loc / name))
        except OSError:
            pytest.skip("cross-dir hardlink not possible here")
        with pytest.raises(PermissionError):
            _tagger().save_to_json(LANG, str(loc))
        assert victim.read_text(encoding="utf-8") == "untouched"


# ==========================================================================
# The rest of the advisory's model-artifact family
# ==========================================================================


class TestSiblingModelArtifactApis:
    def test_transition_parser_parse_outside_root_is_refused(self, sandbox):
        from nltk.parse.transitionparser import TransitionParser

        target = sandbox / "model.pickle"
        target.write_bytes(pickle.dumps(None))
        with pytest.raises(PermissionError):
            TransitionParser("arc-standard").parse([], str(target))

    def test_transition_parser_train_outside_root_is_refused(self, sandbox):
        pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")
        from nltk.parse import DependencyGraph
        from nltk.parse.transitionparser import TransitionParser

        target = sandbox / "trained.pickle"
        _assert_outside(target)
        with pytest.raises(PermissionError):
            TransitionParser("arc-standard").train(
                [DependencyGraph(_GOLD)], str(target), verbose=False
            )
        assert not target.exists(), "refused train still wrote the model"

    def test_transition_parser_round_trip_inside_a_data_root(self, restricted_sandbox):
        pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")
        from nltk.parse import DependencyGraph
        from nltk.parse.transitionparser import TransitionParser

        target = os.path.join(restricted_sandbox, "tp.model")
        parser = TransitionParser("arc-standard")
        parser.train([DependencyGraph(_GOLD)], target, verbose=False)
        assert len(parser.parse([DependencyGraph(_GOLD)], target)) == 1

    def test_save_maxent_params_outside_root_is_refused(self, sandbox):
        numpy = pytest.importorskip("numpy")
        from nltk.classify.maxent import save_maxent_params

        loc = sandbox / "maxent_out"
        _assert_outside(loc / "weights.txt")
        _refused(
            save_maxent_params, numpy.array([1.0]), {("a", "b", "L"): 0}, ["L"], {}, str(loc)
        )
        assert not loc.exists()


# ==========================================================================
# Sibling model-path sinks a native extension / subprocess opens
# ==========================================================================


class TestNativeAndSubprocessModelPaths:
    TRAIN = [[("the", "DT"), ("dog", "NN")], [("a", "DT"), ("cat", "NN")]]

    def test_crf_set_model_file_outside_root_is_refused(self, sandbox):
        from nltk.tag.crf import CRFTagger

        target = sandbox / "model.crf.tagger"
        target.write_bytes(b"not-a-real-model")
        # validate_tool_path runs before the pycrfsuite loader, so no __init__
        # (which needs pycrfsuite) is required to drive the sink.
        tagger = object.__new__(CRFTagger)
        with pytest.raises(PermissionError):
            tagger.set_model_file(str(target))

    def test_crf_train_outside_root_is_refused_before_writing(self, sandbox):
        pytest.importorskip("pycrfsuite")
        from nltk.tag.crf import CRFTagger

        target = sandbox / "trained.crf.tagger"
        with pytest.raises(PermissionError):
            CRFTagger().train(self.TRAIN, str(target))
        assert not target.exists(), "refused train still wrote the model"

    def test_crf_round_trip_inside_a_data_root(self, restricted_sandbox):
        pytest.importorskip("pycrfsuite")
        from nltk.tag.crf import CRFTagger

        target = os.path.join(restricted_sandbox, "model.crf")
        CRFTagger().train(self.TRAIN, target)
        reloaded = CRFTagger()
        reloaded.set_model_file(target)
        assert reloaded.tag(["the", "dog"]) == [("the", "DT"), ("dog", "NN")]

    def test_stanford_tag_sents_refuses_outside_model(self, sandbox, monkeypatch):
        import nltk.tag.stanford as stanford

        def _no_jvm(*args, **kwargs):
            raise AssertionError("the JVM was spawned with an outside model")

        monkeypatch.setattr(stanford, "java", _no_jvm)
        target = sandbox / "english-bidirectional-distsim.tagger"
        target.write_bytes(b"model")
        tagger = object.__new__(stanford.StanfordPOSTagger)
        tagger._stanford_model = str(target)
        tagger._stanford_jar = "unused.jar"
        tagger._encoding = "utf8"
        tagger.java_options = "-mx1000m"
        with pytest.raises(PermissionError):
            tagger.tag_sents([["What", "is", "the", "airspeed"]])

    def test_hunpos_init_refuses_outside_model(self, sandbox, monkeypatch):
        import nltk.tag.hunpos as hunpos

        def _no_spawn(*args, **kwargs):
            raise AssertionError("hunpos-tag was spawned with an outside model")

        model = sandbox / "en_wsj.model"
        model.write_bytes(b"model")
        monkeypatch.setattr(hunpos, "find_binary", lambda *a, **k: "hunpos-tag")
        monkeypatch.setattr(hunpos, "Popen", _no_spawn)
        with pytest.raises(PermissionError):
            hunpos.HunposTagger(str(model), path_to_bin="hunpos-tag")


# ==========================================================================
# The shared guards and the in-sandbox staging helper
# ==========================================================================


class TestToolPathGuards:
    @pytest.mark.parametrize("value", ["", "   ", "-Xevil", "http://evil/x"])
    def test_malformed_values_are_refused(self, value, restricted_sandbox):
        with pytest.raises(PermissionError):
            pathsec.validate_tool_path(value)
        with pytest.raises(PermissionError):
            pathsec.validate_tool_dir(value)

    def test_write_destination_may_not_exist(self, restricted_sandbox):
        target = os.path.join(restricted_sandbox, "new.json")
        assert pathsec.validate_tool_path(target, must_exist=False) == target
        with pytest.raises(FileNotFoundError):
            pathsec.validate_tool_path(target)

    def test_make_staging_dir_stages_inside_the_root(self, restricted_sandbox):
        staged = nltk.data.make_staging_dir(prefix="nltk_probe_")
        assert pathlib.Path(staged).resolve().is_relative_to(
            pathlib.Path(restricted_sandbox).resolve()
        )
        assert pathsec.is_private_dir(staged)

    @pytest.mark.parametrize("prefix", ["../x", "a/b", "..", "a\x00b"])
    def test_make_staging_dir_refuses_a_path_shaped_prefix(
        self, prefix, restricted_sandbox
    ):
        with pytest.raises(ValueError):
            nltk.data.make_staging_dir(prefix=prefix)

    def test_make_staging_dir_refuses_without_a_writable_root(
        self, tmp_path, monkeypatch
    ):
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x")
        monkeypatch.setattr(nltk.data, "path", [str(blocker / "sub")])
        with pytest.raises(PermissionError):
            nltk.data.make_staging_dir(prefix="nltk_probe_")
