"""Fixed order of model inputs; IDs and labels are never numerical features."""

SCHEMA_VERSION = "avito-feed-v1"

CANDIDATE_CONTINUOUS = (
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "rank_f1",
    "rank_f2",
    "rank_f3",
    "rank_f4",
    "rank_f5",
    "user_item_cosine",
    "user_item_signed_logdot",
    "recent10_max_cosine",
    "candidate_category_share",
    "history_category_share",
    "history_category_last_log",
)
SHARED_CONTINUOUS = (
    "history_length_log",
    "candidate_count_log",
    "known_history_categories_log",
    "valid_history_vectors_log",
    "known_history_items_log",
    "valid_recent_vectors_log",
    "history_repeat_fraction",
)

# Each file is a contiguous typed array. Offsets delimit complete feeds.
ARRAY_LAYOUT = {
    "candidate_offsets": ("int64", ()),
    "history_offsets": ("int64", ()),
    "feed_id": ("int32", ()),
    "user_id": ("int32", ()),
    "timestamp": ("int32", ()),
    "user_vector": ("int8", (128,)),
    "feed_static": ("float32", (8,)),
    "positives": ("int32", ()),
    "candidate_static": ("float32", (13,)),
    "candidate_flags": ("uint8", (2,)),
    "candidate_category": ("uint8", ()),
    "candidate_index": ("int32", ()),
    "item_id": ("int32", ()),
    "target": ("int8", ()),
    "history_category": ("uint8", ()),
    "history_type": ("uint8", ()),
    "history_source": ("uint8", ()),
    "history_index": ("int32", ()),
    "history_aux": ("float32", (2,)),
}
