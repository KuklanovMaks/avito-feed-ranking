"""Сборка финального ранжирования из сохранённых прогнозов, без GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["feed_id", "item_id"]
ANCHOR = "residual_trajectory_slate.parquet"
LIGHT = "test_kd_light6_s268.parquet"
FIRST = "test_kd_full192_pair_s126.parquet"
SECOND = "test_kd_full192_pair_s127.parquet"
W5 = "nn_w5_e10_base_s951"


class FeedGroups:
    """Строки, отсортированные по ленте и товару, и границы каждой ленты."""

    def __init__(self, keys):
        if keys.empty or keys.isna().any().any() or keys.duplicated().any():
            raise ValueError("Ожидается одна строка на каждую пару feed_id, item_id")
        self.keys = keys.sort_values(KEYS, ignore_index=True)
        feeds = self.keys.feed_id.to_numpy()
        self.starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(feeds)])
        self.group = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.item = self.keys.item_id.to_numpy()

    def align(self, frame, columns):
        if len(frame) != len(self.keys):
            raise ValueError("Разное число кандидатов в прогнозах")
        rows = self.keys.merge(frame[KEYS + columns], on=KEYS, how="left", validate="one_to_one")
        if not np.isfinite(rows[columns].to_numpy()).all():
            raise ValueError("Отсутствует кандидат или его оценка")
        return rows

    def standardize(self, values):
        values = np.asarray(values, dtype=np.float64)
        means = np.add.reduceat(values, self.starts) / self.sizes
        centered = values - means[self.group]
        variance = np.add.reduceat(centered**2, self.starts) / self.sizes
        return centered / np.maximum(np.sqrt(variance[self.group]), 1e-6)

    def member(self, frame):
        rows = self.align(frame, ["trainonly", "adapted"])
        train = self.standardize(rows.trainonly)
        adapted = self.standardize(rows.adapted)
        return self.standardize((train + adapted) / 2)

    def ordinal(self, scores):
        order = np.lexsort((self.item, -scores, self.group))
        position = np.arange(len(order)) - self.starts[self.group]
        result = np.empty(len(scores), dtype=np.float32)
        result[order] = self.sizes[self.group] - 1 - position
        return result


def assemble(anchor, light, first, second, w5_train, w5_adapted):
    groups = FeedGroups(anchor[KEYS])
    anchor_score = groups.align(anchor, ["score"]).score.to_numpy()

    # Экспорт первого студента сохраняет исходный порядок flat-массивов W5.
    w5 = first[KEYS].assign(trainonly=w5_train, adapted=w5_adapted)
    w5 = groups.align(w5, ["trainonly", "adapted"])
    single = groups.standardize(w5.trainonly) + groups.standardize(w5.adapted)

    # Известны порядок опорной модели и реальные расстояния между оценками W5.
    by_anchor = np.lexsort((groups.item, anchor_score, groups.group))
    by_w5 = np.lexsort((groups.item, single, groups.group))
    restored = np.empty(len(anchor))
    restored[by_anchor] = groups.standardize(single)[by_w5]

    first_score = groups.member(first)
    previous = restored / 3 + groups.member(light) / 6 + first_score / 2
    final = previous + (groups.member(second) - first_score) / 4
    ranked = groups.keys.assign(score=groups.ordinal(final))
    return anchor[KEYS].merge(ranked, on=KEYS, validate="one_to_one", sort=False)


def assemble_student(frame):
    """Сабмит первого широкого студента по исходной оценке до адаптации."""
    groups = FeedGroups(frame[KEYS])
    rows = groups.align(frame, ["trainonly"])
    ranked = groups.keys.assign(score=groups.ordinal(rows.trainonly.to_numpy()))
    return frame[KEYS].merge(ranked, on=KEYS, validate="one_to_one", sort=False)


def verify_inputs(directory, anchor=None, student_only=False):
    manifest = Path(__file__).parent / "results" / "input_sha256.json"
    for name, expected in json.loads(manifest.read_text()).items():
        if student_only and name != FIRST:
            continue
        file = anchor if name == ANCHOR and anchor is not None else directory / name
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Контрольная сумма исходного эксперимента отличается: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Каталог с прогнозами нейросетей"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--student-only",
        action="store_true",
        help="Собрать сабмит первого широкого студента по одному файлу прогноза",
    )
    mode.add_argument(
        "--anchor",
        type=Path,
        help=f"Ранжирование с поправками (по умолчанию --inputs/{ANCHOR})",
    )
    parser.add_argument("--output", type=Path, required=True, help="Путь для итогового parquet")
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Сверить SHA-256 всех входов с исходным запуском",
    )
    args = parser.parse_args()
    if args.verify_inputs:
        verify_inputs(args.inputs, args.anchor, args.student_only)
    if args.student_only:
        first = pd.read_parquet(args.inputs / FIRST, columns=[*KEYS, "trainonly"])
        result = assemble_student(first)
    else:
        anchor = pd.read_parquet(args.anchor or args.inputs / ANCHOR)
        light, first, second = (
            pd.read_parquet(args.inputs / name) for name in (LIGHT, FIRST, SECOND)
        )
        train = np.load(args.inputs / f"{W5}_trainonly_test.npy", allow_pickle=False)
        adapted = np.load(args.inputs / f"{W5}_n2cpv3s3_test.npy", allow_pickle=False)
        result = assemble(anchor, light, first, second, train, adapted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"{args.output}: {len(result):,} строк, {result.feed_id.nunique():,} лент")


if __name__ == "__main__":
    main()
