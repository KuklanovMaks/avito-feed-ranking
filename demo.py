"""Пример финального смешивания для двух вымышленных лент."""

import numpy as np
import pandas as pd

from build_submission import assemble


def main():
    keys = pd.DataFrame({"feed_id": [1, 1, 1, 2, 2], "item_id": [12, 10, 11, 20, 21]})
    anchor = keys.assign(score=[2, 1, 0, 0, 1])
    light = keys.assign(trainonly=[1, 3, 0, 1, 4], adapted=[1, 4, 0, 2, 3])
    first = keys.assign(trainonly=[2, 3, 0, 1, 5], adapted=[1, 3, 0, 2, 4])
    second = keys.assign(trainonly=[1, 4, 0, 1, 3], adapted=[2, 4, 0, 2, 3])
    w5_train = np.array([3.0, 2.0, 0.0, 1.0, 4.0])
    w5_adapted = np.array([3.0, 2.5, 0.0, 1.0, 3.0])
    ranking = assemble(anchor, light, first, second, w5_train, w5_adapted)
    print(ranking.sort_values(["feed_id", "score"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
