"""Materialize the two inference splits needed to adapt an already trained compact W5."""

from avito_ranker.features import covisitation, feed_context, finetune_extras, item_counts
from avito_ranker.features.names import FINETUNE_EXTRAS
from avito_ranker.features.store import load_input, save_inputs, set_threads
from avito_ranker.model import read_checkpoint
from avito_ranker.paths import path

from cutoff_adaptation import MEMBER, PARENT


def prepare():
    set_threads(8)
    parent = read_checkpoint(PARENT / "runs/checkpoints" / (MEMBER + ".pt"))
    base_names = {column.file for column in parent.config.view.columns}
    extra_names = {name for name in FINETUNE_EXTRAS if not name.startswith("pre_")}
    output = path("data.feature_cache")
    names = base_names | extra_names
    available = lambda split, keys: all(
        (output / split / (name + ".npy")).is_file() for name in keys
    )
    splits = [s for s in ("val", "test") if not available(s, names)]
    if not splits:
        return
    cv_names = {"seq_cv_invd20", "seq_cv_pop", "seq_cv_norm"}
    missing_cv = [s for s in splits if not available(s, cv_names)]
    for split, cols in (covisitation.build_eval(missing_cv) if missing_cv else {}).items():
        save_inputs(output, split, cols)
    tables = item_counts.load_count_tables()
    for split in splits:
        print("Building adaptation inputs", split, flush=True)
        context_names = {name for name in base_names if name.startswith("ctx_")}
        if not available(split, context_names):
            save_inputs(output, split, feed_context.build_feed_context(split))
        count_names = {name for name in base_names if name.startswith("it_hist_")}
        if not available(split, count_names):
            save_inputs(
                output, split, item_counts.leave_user_out_counts(split, tables, (0, 1, 2, 3, 4))
            )
        cv = {name: load_input(split, name) for name in cv_names}
        base = feed_context.base_similarity(split)
        cols = {"centrality": base["centrality"]}
        cols.update(finetune_extras.count_columns(split, tables))
        cols.update(finetune_extras.covisitation_columns(split, cv))
        cols.update(finetune_extras.history_matches(split))
        cols.update(feed_context.build_neighbours(split, base))
        save_inputs(output, split, {name: cols[name] for name in extra_names})
        if not available(split, names):
            raise ValueError(f"Incomplete {split} feature set")
        print("Ready", split, len(names), "distinct input files", flush=True)


if __name__ == "__main__":
    prepare()
