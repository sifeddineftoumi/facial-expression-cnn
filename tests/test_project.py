"""Tests de la phase 1 : configuration, dataset, prétraitement, modèle.

DONNÉES SYNTHÉTIQUES : tous les tests (sauf `test_real_fer2013_if_present`)
utilisent de minuscules images artificielles générées dans un dossier
temporaire nommé `SYNTHETIC_FER_TEST_DATA`. Elles ne sont JAMAIS écrites dans
`data/fer2013/` et ne prétendent pas être FER-2013.

Astuce de conception : chaque image synthétique est un aplat dont la valeur de
pixel encode sa classe ET son split :
    train : 20 + 30*classe + i      (i = 0..9)
    test  : 30 + 30*classe + j      (j = 0..3)
On peut ainsi vérifier, à partir des pixels reçus par le modèle, que l'image
correspond bien au label, et que train/validation et test ne partagent rien.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import check_dataset as check_dataset_cli
from fer import config
from fer import dataset_check as dc
from fer.dataset import (
    DatasetError,
    assert_no_overlap,
    collect_samples,
    compute_class_counts,
    compute_class_weights,
    create_test_dataset,
    create_train_val_datasets,
    make_tf_dataset,
    split_train_validation,
)
from fer.model import build_cnn, build_compiled_model, compile_model, set_global_seed
from fer.preprocessing import (
    add_batch_dimension,
    encode_labels,
    load_image,
    normalize_pixels,
    preprocess_array,
    resize_image,
)

N_TRAIN_PER_CLASS = 10
N_TEST_PER_CLASS = 4


# --------------------------------------------------------------------------- #
# Fabrication des données synthétiques
# --------------------------------------------------------------------------- #
def _train_value(class_index: int, i: int) -> int:
    return 20 + 30 * class_index + i


def _test_value(class_index: int, j: int) -> int:
    return 30 + 30 * class_index + j


def _class_from_value(value: int) -> int:
    return (value - 20) // 30


def _write_flat_png(path: Path, value: int, size: tuple[int, int] = (48, 48)) -> None:
    """Écrit un aplat uniforme (niveaux de gris) de dimensions `size` = (largeur, hauteur)."""
    array = np.full((size[1], size[0]), value, dtype=np.uint8)
    Image.fromarray(array).save(path)


def _build_synthetic_root(root: Path) -> Path:
    for split, count, value_fn in (
        ("train", N_TRAIN_PER_CLASS, _train_value),
        ("test", N_TEST_PER_CLASS, _test_value),
    ):
        for class_index, class_name in enumerate(config.CLASS_NAMES):
            class_dir = root / split / class_name
            class_dir.mkdir(parents=True)
            for n in range(count):
                _write_flat_png(class_dir / f"synthetic_{class_name}_{n:03d}.png", value_fn(class_index, n))
    return root


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    root = _build_synthetic_root(tmp_path_factory.mktemp("SYNTHETIC_FER_TEST_DATA"))
    # Garde-fou : les données synthétiques ne doivent jamais se trouver dans le vrai dossier FER-2013.
    assert not root.resolve().is_relative_to(config.FER_DIR.resolve())
    return root


@pytest.fixture()
def fresh_root(synthetic_root, tmp_path) -> Path:
    """Copie modifiable du jeu synthétique (pour les tests qui le dégradent)."""
    target = tmp_path / "SYNTHETIC_FER_TEST_DATA_COPY"
    shutil.copytree(synthetic_root, target)
    return target


@pytest.fixture(scope="module")
def model():
    set_global_seed(config.RANDOM_SEED)
    return build_compiled_model()


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_classes():
    assert config.NUM_CLASSES == 7
    assert len(set(config.CLASS_NAMES)) == 7
    assert set(config.CLASS_NAMES) == {
        "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
    }
    # Ordre alphabétique = ordre des dossiers FER-2013 et de Keras.
    assert config.CLASS_NAMES == tuple(sorted(config.CLASS_NAMES))
    for index, name in enumerate(config.CLASS_NAMES):
        assert config.CLASS_TO_INDEX[name] == index
        assert config.INDEX_TO_CLASS[index] == name


def test_config_image_shape():
    assert config.IMAGE_SIZE == (48, 48)
    assert config.INPUT_SHAPE == (48, 48, 1)
    assert config.IMAGE_CHANNELS == 1


def test_config_paths_are_project_relative():
    assert (config.PROJECT_ROOT / "fer" / "config.py").is_file()
    assert config.FER_DIR == config.PROJECT_ROOT / "data" / "fer2013"
    assert config.TRAIN_DIR == config.FER_DIR / "train"
    assert config.TEST_DIR == config.FER_DIR / "test"
    assert config.TRAIN_DIR != config.TEST_DIR
    assert config.MODELS_DIR.parent == config.PROJECT_ROOT
    assert config.RESULTS_DIR.parent == config.PROJECT_ROOT


def test_config_values_are_sane():
    assert config.BATCH_SIZE >= 1
    assert 0.0 < config.VALIDATION_SPLIT < 1.0
    assert all(e.startswith(".") and e == e.lower() for e in config.ALLOWED_EXTENSIONS)


# --------------------------------------------------------------------------- #
# Vérification du dataset
# --------------------------------------------------------------------------- #
def test_check_dataset_on_synthetic_is_ok(synthetic_root):
    report = dc.check_dataset(synthetic_root)
    assert report.ok, report.errors
    assert report.warnings == []
    assert report.splits["train"].counts() == {c: N_TRAIN_PER_CLASS for c in config.CLASS_NAMES}
    assert report.splits["test"].counts() == {c: N_TEST_PER_CLASS for c in config.CLASS_NAMES}
    cls = report.splits["train"].classes["happy"]
    assert cls.sizes == {(48, 48): N_TRAIN_PER_CLASS}
    assert cls.modes == {"L": N_TRAIN_PER_CLASS}
    index = config.CLASS_TO_INDEX["happy"]
    assert cls.pixel_min == _train_value(index, 0)
    assert cls.pixel_max == _train_value(index, N_TRAIN_PER_CLASS - 1)


def test_check_dataset_missing_root(tmp_path):
    report = dc.check_dataset(tmp_path / "does_not_exist")
    assert not report.ok and not report.root_exists
    assert "introuvable" in report.errors[0]


def test_check_dataset_missing_class(fresh_root):
    shutil.rmtree(fresh_root / "train" / "fear")
    report = dc.check_dataset(fresh_root)
    assert not report.ok
    assert any("classe manquante : 'fear'" in e for e in report.errors)


def test_check_dataset_missing_split(fresh_root):
    shutil.rmtree(fresh_root / "test")
    report = dc.check_dataset(fresh_root)
    assert not report.ok
    assert any("[test]" in e and "introuvable" in e for e in report.errors)


def test_check_dataset_detects_unreadable_image(fresh_root):
    (fresh_root / "train" / "happy" / "corrupt.png").write_bytes(b"ceci n'est pas une image")
    report = dc.check_dataset(fresh_root)
    assert not report.ok
    assert report.splits["train"].classes["happy"].unreadable == ["corrupt.png"]
    assert any("illisible" in e for e in report.errors)


def test_check_dataset_extensions(fresh_root):
    happy = fresh_root / "train" / "happy"
    (happy / "notes.txt").write_text("pas une image")
    (happy / ".DS_Store").write_bytes(b"\x00")
    shutil.copy(happy / "synthetic_happy_000.png", happy / "UPPERCASE.PNG")
    report = dc.check_dataset(fresh_root)
    cls = report.splits["train"].classes["happy"]
    assert report.ok  # les fichiers ignorés ne sont pas bloquants
    assert cls.accepted_files == N_TRAIN_PER_CLASS + 1  # l'extension .PNG est acceptée
    assert cls.ignored_files == 2
    assert any("fichier(s) ignoré(s)" in w for w in report.warnings)
    names = [p.name for p in dc.list_image_files(happy)]
    assert "notes.txt" not in names and ".DS_Store" not in names and "UPPERCASE.PNG" in names


def test_check_dataset_warns_on_resolution_and_mode(fresh_root):
    sad = fresh_root / "train" / "sad"
    _write_flat_png(sad / "big.png", 100, size=(96, 96))
    Image.new("RGB", (48, 48), (10, 20, 30)).save(sad / "color.png")
    report = dc.check_dataset(fresh_root)
    assert report.ok
    assert any("résolution" in w for w in report.warnings)
    assert any("niveaux de gris" in w for w in report.warnings)


def test_check_dataset_warns_on_class_imbalance(fresh_root):
    disgust = fresh_root / "train" / "disgust"
    for n in range(int(config.IMBALANCE_WARNING_RATIO) * N_TRAIN_PER_CLASS):
        _write_flat_png(disgust / f"extra_{n}.png", 5)
    report = dc.check_dataset(fresh_root)
    assert any("déséquilibrées" in w for w in report.warnings)


def test_check_dataset_partial_inspection_keeps_exact_counts(synthetic_root):
    report = dc.check_dataset(synthetic_root, max_inspect_per_class=3)
    cls = report.splits["train"].classes["angry"]
    assert cls.accepted_files == N_TRAIN_PER_CLASS and cls.inspected == 3
    assert "inspection partielle" in dc.format_report(report)


def test_duplicates_none_in_synthetic(synthetic_root):
    report = dc.check_dataset(synthetic_root, check_duplicates=True)
    assert report.duplicates is not None and report.duplicates.groups == []


def test_duplicates_detected_across_and_within_splits(fresh_root):
    src = fresh_root / "train" / "happy" / "synthetic_happy_000.png"
    shutil.copy(src, fresh_root / "test" / "happy" / "copy_of_train.png")  # train <-> test
    shutil.copy(src, fresh_root / "train" / "sad" / "same_pixels_other_class.png")  # conflit d'étiquette
    dup = dc.check_dataset(fresh_root, check_duplicates=True).duplicates
    assert len(dup.groups) == 1 and len(dup.groups[0]) == 3
    assert len(dup.cross_split_groups) == 1
    assert len(dup.label_conflicts) == 1


def test_format_report_content(synthetic_root, fresh_root):
    ok_text = dc.format_report(dc.check_dataset(synthetic_root))
    for name in config.CLASS_NAMES:
        assert name in ok_text
    assert "[OK]" in ok_text and "48x48" in ok_text
    shutil.rmtree(fresh_root / "train" / "fear")
    bad_text = dc.format_report(dc.check_dataset(fresh_root))
    assert "[ÉCHEC]" in bad_text and "MANQUANTE" in bad_text


def test_check_dataset_cli_exit_codes(synthetic_root, tmp_path, capsys):
    assert check_dataset_cli.main(["--root", str(synthetic_root)]) == 0
    assert "RAPPORT DE VÉRIFICATION" in capsys.readouterr().out
    assert check_dataset_cli.main(["--root", str(tmp_path / "absent")]) == 1
    assert check_dataset_cli.main(["--root", str(synthetic_root), "--max-par-classe", "0"]) == 2


# --------------------------------------------------------------------------- #
# Collecte des échantillons et labels
# --------------------------------------------------------------------------- #
def test_collect_samples_label_order_matches_config(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    assert len(paths) == len(labels) == N_TRAIN_PER_CLASS * config.NUM_CLASSES
    assert labels.dtype == np.int64
    for path, label in zip(paths, labels):
        assert config.CLASS_NAMES[label] == Path(path).parent.name
    # Les labels apparaissent dans l'ordre des classes : 0,0,...,1,1,...,6.
    assert list(np.unique(labels)) == list(range(config.NUM_CLASSES))
    assert list(labels) == sorted(labels)


def test_collect_samples_errors(synthetic_root, fresh_root, tmp_path):
    with pytest.raises(DatasetError, match="introuvable"):
        collect_samples(tmp_path / "absent")
    # Classe absente.
    shutil.rmtree(fresh_root / "train" / "fear")
    with pytest.raises(DatasetError, match="fear"):
        collect_samples(fresh_root / "train")
    # Classe présente mais vide.
    (fresh_root / "train" / "fear").mkdir()
    with pytest.raises(DatasetError, match="Aucune image"):
        collect_samples(fresh_root / "train")


def test_encode_labels_one_hot():
    encoded = encode_labels(np.array([0, 3, 6]))
    assert encoded.shape == (3, 7) and encoded.dtype == np.float32
    assert np.array_equal(encoded.sum(axis=1), np.ones(3))
    assert np.array_equal(encoded.argmax(axis=1), [0, 3, 6])
    with pytest.raises(ValueError):
        encode_labels(np.array([7]))
    with pytest.raises(ValueError):
        encode_labels(np.array([-1]))
    with pytest.raises(ValueError):
        encode_labels(np.zeros((2, 2), dtype=int))


# --------------------------------------------------------------------------- #
# Séparation train / validation (absence de fuite)
# --------------------------------------------------------------------------- #
def test_split_has_no_leakage_and_is_stratified(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    train_p, val_p, train_y, val_y = split_train_validation(paths, labels, 0.2, seed=1)
    assert set(train_p).isdisjoint(val_p)
    assert sorted(train_p + val_p) == sorted(paths)  # rien perdu, rien dupliqué
    assert len(train_p) == len(train_y) and len(val_p) == len(val_y)
    assert len(val_p) == round(0.2 * len(paths))
    # Stratification : chaque classe est représentée dans la validation, à proportion égale.
    assert list(compute_class_counts(val_y)) == [2] * config.NUM_CLASSES
    assert list(compute_class_counts(train_y)) == [8] * config.NUM_CLASSES
    # Chaque label reste associé à son fichier après séparation.
    for p, y in list(zip(train_p, train_y)) + list(zip(val_p, val_y)):
        assert config.CLASS_NAMES[y] == Path(p).parent.name


def test_split_is_reproducible_and_seed_dependent(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    first = split_train_validation(paths, labels, 0.2, seed=7)
    again = split_train_validation(paths, labels, 0.2, seed=7)
    other = split_train_validation(paths, labels, 0.2, seed=8)
    assert first[0] == again[0] and first[1] == again[1]
    assert first[1] != other[1]


def test_split_rejects_bad_arguments(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            split_train_validation(paths, labels, bad)
    with pytest.raises(ValueError):
        split_train_validation(paths[:-1], labels)


def test_assert_no_overlap_raises():
    assert_no_overlap(["a", "b"], ["c"], "train", "val")
    with pytest.raises(DatasetError, match="Fuite"):
        assert_no_overlap(["a", "b"], ["b", "c"], "train", "val")


def test_class_weights():
    labels = np.array([0] * 4 + [1] * 2 + [2] * 2 + [3] * 2 + [4] * 2 + [5] * 2 + [6] * 2)
    weights = compute_class_weights(labels)
    assert set(weights) == set(range(7))
    assert weights[0] < weights[1]  # la classe majoritaire pèse moins
    assert weights[0] == pytest.approx(16 / (7 * 4))
    with pytest.raises(DatasetError):
        compute_class_weights(np.array([0, 1, 2]))  # classes 3..6 absentes


# --------------------------------------------------------------------------- #
# Prétraitement
# --------------------------------------------------------------------------- #
def test_normalize_pixels_range_and_dtype():
    out = normalize_pixels(tf.constant([[0, 128, 255]], dtype=tf.uint8)).numpy()
    assert out.dtype == np.float32
    assert out[0, 0] == 0.0 and out[0, 2] == 1.0
    assert out[0, 1] == pytest.approx(128 / 255)


def test_resize_is_identity_on_48x48():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(48, 48, 1)).astype(np.float32)
    assert np.allclose(resize_image(tf.constant(image)).numpy(), image, atol=1e-3)


def test_resize_changes_other_sizes_to_48x48():
    for shape in ((96, 96, 1), (30, 60, 1), (200, 120, 1)):
        out = resize_image(tf.zeros(shape))
        assert out.shape == (48, 48, 1)


def test_preprocess_array_shapes_and_range():
    rng = np.random.default_rng(1)
    for shape in ((48, 48), (48, 48, 1), (100, 80, 3), (64, 64, 4)):
        out = preprocess_array(rng.integers(0, 256, size=shape, dtype=np.uint8))
        assert out.shape == (48, 48, 1)
        assert out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0
    assert add_batch_dimension(out).shape == (1, 48, 48, 1)
    with pytest.raises(ValueError):
        add_batch_dimension(np.zeros((48, 48)))


def test_preprocess_array_color_order():
    red_rgb = np.zeros((48, 48, 3), dtype=np.uint8)
    red_rgb[..., 0] = 255
    # Rouge pur : luminance 0,299 ; interprété comme BGR, ce même tableau est du bleu pur : 0,114.
    assert preprocess_array(red_rgb, "rgb").mean() == pytest.approx(0.299, abs=0.01)
    assert preprocess_array(red_rgb, "bgr").mean() == pytest.approx(0.114, abs=0.01)


def test_preprocess_array_rejects_invalid_input():
    with pytest.raises(ValueError):
        preprocess_array(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_array(np.zeros((48, 48, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_array(np.zeros((4, 48, 48, 1), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_array(np.full((48, 48), 300.0))
    with pytest.raises(ValueError):
        preprocess_array(np.full((48, 48), np.nan))
    with pytest.raises(ValueError):
        preprocess_array(np.zeros((48, 48), dtype=np.uint8), channel_order="hsv")


def test_file_pipeline_matches_array_pipeline(tmp_path):
    """Entraînement (fichier) et inférence (tableau) doivent produire les mêmes valeurs."""
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
    path = tmp_path / "synthetic_noise.png"
    Image.fromarray(pixels).save(path)
    from_file = load_image(tf.constant(str(path))).numpy()
    from_array = preprocess_array(pixels)
    assert from_file.shape == (48, 48, 1)
    assert np.allclose(from_file, from_array, atol=1e-6)
    assert np.allclose(from_file[..., 0], pixels / 255.0, atol=1e-3)


def test_load_image_resizes_and_converts_color(tmp_path):
    big = tmp_path / "synthetic_big_rgb.png"
    Image.new("RGB", (120, 90), (200, 200, 200)).save(big)
    out = load_image(tf.constant(str(big))).numpy()
    assert out.shape == (48, 48, 1)
    assert out.mean() == pytest.approx(200 / 255, abs=0.01)


# --------------------------------------------------------------------------- #
# Pipeline tf.data
# --------------------------------------------------------------------------- #
def _pixel_values(images: np.ndarray) -> np.ndarray:
    """Valeur entière (0..255) de chaque aplat d'un lot (B, 48, 48, 1)."""
    return np.rint(images.mean(axis=(1, 2, 3)) * config.PIXEL_MAX).astype(int)


def test_tf_dataset_batches_shapes_dtype_range(synthetic_root):
    bundle = create_train_val_datasets(synthetic_root / "train", batch_size=16, seed=3)
    images, labels = next(iter(bundle.train_ds))
    assert images.shape[1:] == (48, 48, 1) and images.dtype == tf.float32
    assert labels.shape[1:] == (7,) and labels.dtype == tf.float32
    assert images.shape[0] == labels.shape[0] <= 16
    assert float(tf.reduce_min(images)) >= 0.0 and float(tf.reduce_max(images)) <= 1.0
    assert np.array_equal(labels.numpy().sum(axis=1), np.ones(labels.shape[0]))


def test_images_match_their_labels_end_to_end(synthetic_root):
    """Le pixel reçu par le modèle correspond bien au label (train ET validation)."""
    bundle = create_train_val_datasets(synthetic_root / "train", batch_size=8, seed=3)
    seen = 0
    for dataset in (bundle.train_ds, bundle.val_ds):
        for images, labels in dataset:
            decoded = np.array([_class_from_value(v) for v in _pixel_values(images.numpy())])
            assert np.array_equal(decoded, labels.numpy().argmax(axis=1))
            seen += len(decoded)
    assert seen == N_TRAIN_PER_CLASS * config.NUM_CLASSES


def test_validation_dataset_is_deterministic_and_ordered(synthetic_root):
    bundle = create_train_val_datasets(synthetic_root / "train", batch_size=5, seed=3)
    order_1 = np.concatenate([y.numpy().argmax(1) for _, y in bundle.val_ds])
    order_2 = np.concatenate([y.numpy().argmax(1) for _, y in bundle.val_ds])
    assert np.array_equal(order_1, order_2)
    assert np.array_equal(order_1, bundle.val_labels)


def test_train_dataset_is_shuffled_but_reproducible(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    first = [y.numpy().argmax(1) for _, y in make_tf_dataset(paths, labels, 70, training=True, seed=5)]
    second = [y.numpy().argmax(1) for _, y in make_tf_dataset(paths, labels, 70, training=True, seed=5)]
    assert np.array_equal(first[0], second[0])  # même graine, même ordre
    assert not np.array_equal(first[0], labels)  # ordre mélangé (labels triés à l'origine)
    assert sorted(first[0]) == sorted(labels)  # mêmes échantillons


def test_make_tf_dataset_rejects_bad_input(synthetic_root):
    paths, labels = collect_samples(synthetic_root / "train")
    with pytest.raises(ValueError):
        make_tf_dataset(paths, labels, batch_size=0)
    with pytest.raises(ValueError):
        make_tf_dataset(paths[:-1], labels)
    with pytest.raises(DatasetError):
        make_tf_dataset([], np.array([], dtype=np.int64))


def test_train_val_datasets_only_use_train_folder(synthetic_root):
    bundle = create_train_val_datasets(synthetic_root / "train", seed=11)
    train_root = (synthetic_root / "train").resolve()
    test_root = (synthetic_root / "test").resolve()
    for path in bundle.train_paths + bundle.val_paths:
        resolved = Path(path).resolve()
        assert resolved.is_relative_to(train_root)
        assert not resolved.is_relative_to(test_root)
    assert set(bundle.train_paths).isdisjoint(bundle.val_paths)
    assert len(bundle.train_paths) + len(bundle.val_paths) == N_TRAIN_PER_CLASS * config.NUM_CLASSES
    assert set(bundle.class_weights) == set(range(config.NUM_CLASSES))


def test_test_dataset_is_independent_from_train_and_val(synthetic_root):
    bundle = create_train_val_datasets(synthetic_root / "train", seed=11)
    test = create_test_dataset(synthetic_root / "test", batch_size=6)
    # 1) Aucun fichier commun.
    assert set(test.test_paths).isdisjoint(bundle.train_paths)
    assert set(test.test_paths).isdisjoint(bundle.val_paths)
    # 2) Aucun CONTENU commun (les aplats de train et de test ont des valeurs disjointes).
    def values(dataset):
        return {v for images, _ in dataset for v in _pixel_values(images.numpy())}
    test_values = values(test.test_ds)
    assert test_values.isdisjoint(values(bundle.train_ds) | values(bundle.val_ds))
    # 3) Le test n'est pas mélangé et ses labels restent corrects.
    labels = np.concatenate([y.numpy().argmax(1) for _, y in test.test_ds])
    assert np.array_equal(labels, test.test_labels)
    assert len(labels) == N_TEST_PER_CLASS * config.NUM_CLASSES


def test_train_and_test_folders_cannot_be_confused():
    with pytest.raises(DatasetError, match="test"):
        create_train_val_datasets(config.TEST_DIR)
    with pytest.raises(DatasetError, match="entraînement"):
        create_test_dataset(config.TRAIN_DIR)


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(DatasetError, match="check_dataset.py"):
        create_train_val_datasets(tmp_path / "train")


# --------------------------------------------------------------------------- #
# Modèle CNN
# --------------------------------------------------------------------------- #
def test_model_input_and_output_shapes(model):
    assert model.input_shape == (None, 48, 48, 1)
    assert model.output_shape == (None, config.NUM_CLASSES)
    assert model.name == config.MODEL_NAME
    batch = np.random.default_rng(0).random((5, 48, 48, 1)).astype(np.float32)
    probabilities = model.predict(batch, verbose=0)
    assert probabilities.shape == (5, 7)
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_model_is_reasonably_sized_for_a_laptop(model):
    assert 100_000 < model.count_params() < 5_000_000


def test_model_is_compiled_with_adam_and_categorical_crossentropy(model):
    assert model.optimizer.__class__.__name__ == "Adam"
    assert float(model.optimizer.learning_rate) == pytest.approx(config.LEARNING_RATE)
    assert model.loss == "categorical_crossentropy"


def test_model_contains_expected_layer_types(model):
    kinds = {layer.__class__.__name__ for layer in model.layers}
    assert {"Conv2D", "BatchNormalization", "MaxPooling2D", "Dropout",
            "GlobalAveragePooling2D", "Dense"} <= kinds


def test_flatten_variant_builds():
    flat = build_cnn(use_global_average_pooling=False)
    assert flat.output_shape == (None, 7)
    assert "Flatten" in {layer.__class__.__name__ for layer in flat.layers}
    assert flat.count_params() > build_cnn().count_params()


def test_model_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        build_cnn(input_shape=(48, 48))
    with pytest.raises(ValueError):
        build_cnn(num_classes=1)
    with pytest.raises(ValueError):
        build_cnn(conv_dropout=1.0)
    with pytest.raises(ValueError):
        build_cnn(conv_filters=())
    with pytest.raises(ValueError):
        build_cnn(input_shape=(8, 8, 1))  # trop petit pour 4 blocs de pooling
    with pytest.raises(ValueError):
        compile_model(build_cnn(), learning_rate=0)


def test_pipeline_feeds_model_and_one_epoch_runs(synthetic_root):
    """Intégration : dataset -> modèle -> une époque d'entraînement sur données synthétiques."""
    set_global_seed(config.RANDOM_SEED)
    bundle = create_train_val_datasets(synthetic_root / "train", batch_size=16, seed=config.RANDOM_SEED)
    small = build_compiled_model(conv_filters=(8, 16), l2_weight_decay=0.0)
    history = small.fit(bundle.train_ds, validation_data=bundle.val_ds, epochs=1, shuffle=False, verbose=0)
    assert np.isfinite(history.history["loss"][0])
    assert np.isfinite(history.history["val_loss"][0])
    predictions = small.predict(bundle.val_ds, verbose=0)
    assert predictions.shape == (len(bundle.val_paths), config.NUM_CLASSES)


# --------------------------------------------------------------------------- #
# Vrai FER-2013 (uniquement s'il a été téléchargé)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not (config.TRAIN_DIR.is_dir() and config.TEST_DIR.is_dir()),
    reason="FER-2013 absent de data/fer2013/ : téléchargez-le (voir README.md) pour activer ce test",
)
def test_real_fer2013_if_present():
    report = dc.check_dataset(config.FER_DIR, max_inspect_per_class=200)
    assert report.ok, "\n" + dc.format_report(report)
    for split in ("train", "test"):
        assert set(report.splits[split].classes) == set(config.CLASS_NAMES)
        assert report.splits[split].total_images > 0
